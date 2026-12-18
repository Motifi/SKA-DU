"""Record hashes of all paper inputs and replay the untrained full V heads."""
import hashlib
from pathlib import Path
import tempfile

import torch
from cf_mimo.evaluation import final_r3 as paper
from cf_mimo.evaluation.step2 import (
    ABLATE, LOCK, OUT, PROJECT_ROOT, REUSE, S0, S1, args_for, folder, name, read_json,
    record, relative, sha, witness,
)
from cf_mimo.paths import RUNS_ROOT
from cf_mimo.training.data import make_network_config
from train_supplement import paired_build


def snapshot():
    paths = set()
    for root in (S0,S1):
        paths.update(p for p in root.rglob("*") if p.is_file() and "temp" not in p.relative_to(root).parts)
    for k in paper.KS:
        for term in ("L10","gat","deepfp","deepfp_large","rzf","ska"):
            f = paper.quality(term,k)/"inputs.json"
            if f.is_file():
                paths.add(f)
                meta = read_json(f)
                if meta.get("checkpoint"):
                    paths.add(Path(meta["checkpoint"]))
        for root in [witness(k), RUNS_ROOT / f"as_dugnn_v2/run_1/M50_K{k}"]:
            paths.update(p for p in root.iterdir() if p.is_file())
        for solver in ("WMMSE","G-R-WMMSE"):
            f=paper.PREV / f"solvers/{solver}_K{k}/inputs.json"
            if f.exists():
                paths.add(f)
    paths.update((paper.PREV/"solvers/G-R-WMMSE_K30").glob("*.npz"))
    paths.update(paper.OUT.glob("*.csv"))
    paths.add(paper.OUT/"decision.json")
    paths.add(paper.R2/"samples.csv")
    for sub in ["main","fig5","fig7","fig8","fig9"]:
        paths.update((paper.OUT/sub).glob("*.csv"))
    paths.update((paper.OUT/"fig9/networks").glob("*.npz"))
    paths.add(paper.OUT/"fig9/networks/protocol.json")
    paths.update((paper.R2/"fig8/gr").glob("*.csv"))
    for p in read_json(LOCK)["baseline_checkpoints"].values():
        paths.add(PROJECT_ROOT/p)
        paths.add((PROJECT_ROOT/p).parent/"latest.pt")
    for sub in ("arm1","arm2","deepfp_cf"):
        root = RUNS_ROOT/f"convergence_k30/{sub}/run_1/M50_K30"
        paths.update(p for p in root.iterdir() if p.is_file())
    baseline = {relative(p):sha(p) for p in sorted(paths)}
    record(baseline,OUT/"protected.json")
    print("Protected hashes",len(baseline))


def init():
    results = {}
    for j in REUSE:
        args = args_for(j)
        with tempfile.TemporaryDirectory(dir=OUT/"temp") as td:
            args.run_dir = td
            (Path(td)/"M50_K30").mkdir()
            model = paired_build(args,make_network_config(args,30),"cpu")
            if sha(Path(td)/"M50_K30/streams.json") != sha(folder(j)/"streams.json"):
                raise ValueError("Replayed stream mismatch")
            h = hashlib.sha256()
            for p in model.v_sub_nets.state_dict().values():
                h.update(p.cpu().numpy().tobytes())
            results[name(j)] = h.hexdigest()
        for job in ABLATE:
            if j[0] == job[0] and (folder(job)/"init.json").exists():
                if read_json(folder(job)/"init.json")["v_sha256"] != results[name(j)]:
                    raise ValueError(job)
    record(results,OUT/"v_initialization.json")
    print("V-head initialization matched",results)


if __name__=="__main__":
    snapshot()
    init()
