"""Operation-shape cost model. No wall-clock measurements or training."""
from collections import Counter
import argparse
import math
from pathlib import Path

import pandas as pd
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cf_mimo.evaluation.step2 import GRID, OUT, panel, read, save, record, sha

if __package__:
    from .measure_step2 import ORDER, operation, prepare, solver_spec
else:
    from measure_step2 import ORDER, operation, prepare, solver_spec


CONVENTION = {
    "scope": "Mean per inference over the 20 batch-one input shapes used by timing. CPU inference graph. No external scoring.",
    "MACs": "Matrix, einsum and linear contractions only. Real MAC=2 FLOPs, complex MAC=4 real MACs. Bias additional.",
    "FLOPs": "MACs times two plus remaining scalar arithmetic, normalization, activations, LU solves and EVD model.",
    "complex": "add 2, product 6, product with real 2, division 11, division by real 2, modulus 4.",
    "special": "real sqrt, div, log, angle, exp, tanh, reciprocal and pow each 1; sigmoid 4, softplus 3, GELU 5, affine LayerNorm 7 per scalar plus 3 per row.",
    "solve": "complex LU plus triangular solves, 8 n^3 / 3 + 8 n^2 r per system with r right-hand sides.",
    "spectral": "Hermitian reduction proxy 8 n^3 / 3; add 8 n^3 for eigenvectors. EVD is solver dependent. Also report totals excluding EVD.",
    "DeepFP": "For three-factor einsums apply real scaling to the smaller eligible complex factor then contract.",
    "excluded": "Indexing, memory movements, masking by assignment, comparisons (including max, ReLU and top-k), integer logic, Python scalar bookkeeping, library workspace and convergence-dependent eigensolver details.",
    "solvers": "Actual tensor operations including RZF, power search and internal convergence checks. Read cumulative counts at end of each iteration, reusing converged counts if stopped.",
}


def macs(equation, operands, result):
    left,right = equation.replace(" ","").split("->")
    dims = {}
    for indices, x in zip(left.split(","),operands,strict=True):
        if len(indices)!=x.ndim:
            raise ValueError(equation)
        for label,n in zip(indices,x.shape):
            if dims.setdefault(label,n)!=n:
                raise ValueError(equation)
    reduction = math.prod(n for label,n in dims.items() if label not in right)
    return result.numel()*reduction*(4 if result.is_complex() else 1)


class Arithmetic(TorchDispatchMode):
    """Account for high-level ATen operations emitted under inference_mode."""
    skip = frozenset("""slice real to clamp detach gt unsqueeze _conj clone clamp_min diagonal eye view
        ones_like index index_put_ imag transpose topk zeros arange expand lift_fresh __ior__ nonzero
        select stack view_as_real reshape cat item floor_divide new_full expand_as scatter_reduce_ eq
        zeros_like where contiguous view_as_complex ones isnan any is_nonzero unbind complex squeeze
        max permute relu nonzero_numpy flatten mH diag_embed chunk new_zeros unflatten view_as numpy_T
        bitwise_not detach_ copy_ __and__ lt le""".split())
    unary = dict(reciprocal=1,sqrt=1,log=1,log1p=1,log2=1,exp=1,sigmoid=4,gelu=5,
                 angle=1,softplus=3,tanh=1,square=1,pow=1)

    def __init__(self, solver=None):
        super().__init__()
        self.solver = solver
        self.counts = Counter()
        self.checks = 0
        self.history = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        y = func(*args,**(kwargs or {}))
        op = func._schema.name.removeprefix("aten::")
        if op in self.skip:
            if op == "scatter_reduce_" and args[4] != "amax":
                raise ValueError(args[4])
            return y
        c = self.counts
        x = args[0]
        if op in ("linalg_eigh","linalg_eigvalsh"):
            n = x.shape[-1]
            c["spectral_flops"] += x.numel()*n*(8/3 + (8 if op=="linalg_eigh" else 0))
            c["evd_systems"] += x.numel()//(n*n)
            return y
        if not (y.is_floating_point() or y.is_complex()):
            return y
        size, width = y.numel(), 2 if y.is_complex() else 1
        if op == "linear":
            c["linear_macs"] += size*x.shape[-1]*width**2
            if len(args)>2 and args[2] is not None:
                c["scalar_flops"] += size*width
        elif op in ("matmul","bmm","mm"):
            c["matrix_macs"] += size*x.shape[-1]*width**2
        elif op == "einsum":
            operands = args[1]
            c["matrix_macs"] += macs(x,operands,y)
            if len(operands)==3:
                c["scalar_flops"] += 2*min(t.numel() for t in operands if t.is_complex())
        elif op == "linalg_solve":
            n = x.shape[-1]
            c["lu_flops"] += (2/3*x.numel()*n + 2*n*size)*width**2
            c["lu_systems"] += x.numel()//(n*n)
        elif op == "layer_norm":
            c["norm_flops"] += 7*size + 3*(size//args[1][-1])
        elif op == "linalg_vector_norm":
            c["norm_flops"] += (4 if x.is_complex() else 2)*x.numel()
            if self.solver:
                self.checks += 1
                if self.checks%2==0:
                    snap = c.copy()
                    if self.solver=="GR":
                        # One scalar tensor division in the stopping test follows this norm.
                        snap["scalar_flops"] += 1
                    self.history.append(snap)
        elif op in ("add","sub","rsub","neg"):
            c["scalar_flops"] += size*width
        elif op == "abs":
            c["scalar_flops"] += (4 if x.is_complex() else 1)*size
        elif op in ("mul","div"):
            both = all(isinstance(t,torch.Tensor) and t.is_complex() for t in args[:2])
            c["scalar_flops"] += size*((6 if op=="mul" else 11) if both else width)
        elif op in ("sum","mean"):
            c["scalar_flops"] += (x.numel() - (size if op=="sum" else 0))*width
        elif op == "index_add_":
            c["scalar_flops"] += args[3].numel()*width
        elif op in self.unary:
            c["scalar_flops"] += self.unary[op]*size
        else:
            raise ValueError(f"Unaccounted floating operator {op}")
        return y


def row(key, k, sid, c, executed=0):
    fields = ["linear_macs","matrix_macs","scalar_flops","norm_flops","lu_flops",
              "spectral_flops","lu_systems","evd_systems"]
    data = {field:c[field] for field in fields}
    mac = data["linear_macs"]+data["matrix_macs"]
    total = 2*mac + sum(data[field] for field in fields if field.endswith("_flops"))
    return dict(key=key,K=k,sample_id=sid,executed=executed,macs=mac,flops=total,
                flops_without_evd=total-data["spectral_flops"],**data)


@torch.inference_mode()
def count_one(key, model, data, i):
    op = operation(key,model,data,"cpu")
    solver,limit = solver_spec(key)
    with Arithmetic(solver) as counter:
        op(i)
    if solver:
        hist = counter.history
        if not 0<len(hist)<=limit or counter.checks!=2*len(hist):
            raise ValueError((key,len(hist)))
        return [row(f"{solver}{n}",30,i,hist[min(n,len(hist))-1],min(n,len(hist))) for n in GRID if n<=limit]
    return [row(key,data[0].K,i,counter.counts)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solvers-only", action="store_true")
    partial = parser.parse_args().solvers_only
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = OUT/"cost"
    record(dict(**CONVENTION, script_sha256=sha(Path(__file__))), root/"protocol.json")
    if partial:
        panels = {30:panel(30)}
        models = dict(WMMSE100=None,GR100=None)
        meta = {s:dict(K=30) for s in models}
    else:
        panels,models,meta,_ = prepare()
        record({m:v.get("sha256") for m,v in meta.items()},root/"checkpoints.json")
    blocks = []
    for key in (models if partial else ORDER):
        solver,limit = solver_spec(key)
        if solver and limit!=100:
            continue
        k = meta[key]["K"]
        for i in range(20):
            path = root / f"raw/{key}_{i:02d}.csv"
            if not path.exists():
                save(pd.DataFrame(count_one(key,models[key],panels[k],i)),path)
            blocks.append(read(path))
        print(key, "accounted", flush=True)
    if partial:
        return
    df = pd.concat(blocks,ignore_index=True)
    if set(df.key) != set(ORDER) or not df.groupby("key").size().eq(20).all():
        raise ValueError("Incomplete cost matrix")
    save(df,root/"samples.csv")
    summary = df.drop(columns="sample_id").groupby(["key","K"],sort=False).mean().reset_index()
    save(summary,root/"summary.csv")


if __name__ == "__main__":
    main()
