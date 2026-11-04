# -*- coding: utf-8 -*-
"""Gate-1 smoke checks for the DeepFP-CF shortlist baseline.

DeepFP-CF is the surviving learned shortlist baseline.  Before any training
budget is spent it must clear the same numerical gates:

  1. forward + backward on a realistic batch ``B=4, M=50, N=4, K=10`` produces
     finite outputs and finite gradients for every trainable tensor;
  2. the model output satisfies the per-AP power constraint
     ``||V_m||_F^2 <= P_max`` (``max_ap_power <= P_max + 1e-6``);
  3. inactive AP--UE links are exactly zero (``max(|V[S == 0]|) == 0``);
  4. the model is user-permutation equivariant: permuting ``H``/``S``/``alpha``
     along ``K`` permutes ``V`` identically, to ``< 1e-5`` in float32 and
     ``< 1e-12`` in float64;
  5. a checkpoint written in the repository format round-trips through
     ``load_deepfp_cf`` bit-exactly (``max_diff == 0.0``,
     ``missing=0, unexpected=0``).

The float64 pass deep-copies the model and casts every real/complex parameter
to the matching 64-bit dtype, so no float32 tensor can mask an equivariance
bug.  ``DeepFP_CF.forward`` honours the step block's parameter dtype for the
same reason.

Run:
  .venv\\Scripts\\python.exe scripts/measure/smoke_shortlist_baselines.py
Exit code 0 with ``PASS smoke_shortlist_baselines`` on success; any failed
check raises and exits non-zero.
"""
from __future__ import annotations

import contextlib
import copy
import io
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch

from cf_mimo.evaluation import (
    build_deepfp_cf,
    load_deepfp_cf,
)
from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.physics import gen_channel_batch
from cf_mimo.solvers import select_topk_association
from cf_mimo.training import build_user_weights_from_scaled_H

B, M, N, K = 4, 50, 4, 10
P_MAX = 0.2
AP_LIMIT, UE_LIMIT = 8, 4

SMOKE_ROOT = PROJECT_ROOT / "runs" / "_smoke_shortlist"

FLOAT32_TOL = 1e-5
FLOAT64_TOL = 1e-12

# Checkpoint args exactly as the training entrypoint records them
# (defaults from train_deepfp_cf.py).
MODEL_SPECS = {
    "DeepFP-CF": {
        "args": {
            "N": N,
            "cf_layers": 8,
            "cf_hidden": 64,
            "cf_init_mode": "mrt",
        },
        "build": build_deepfp_cf,
        "load": load_deepfp_cf,
    },
}


# =========================================================
# Inputs
# =========================================================
def _cf_net() -> SimpleNamespace:
    return SimpleNamespace(
        N=N, M=M, K=K, P_max=P_MAX,
        AP_limit=AP_LIMIT, UE_limit=UE_LIMIT,
    )


def _make_batch(dtype: torch.dtype):
    """Realistic CN channel: random AP/UE positions -> pathloss + Rayleigh."""
    rdtype = torch.float64 if dtype == torch.complex128 else torch.float32
    area = 650.0
    ap_pos = torch.rand(B, M, 2) * area
    ue_pos = torch.rand(B, K, 2) * area
    H = gen_channel_batch(ap_pos, ue_pos, N)
    H = H.to(dtype)
    S = select_topk_association(H, AP_LIMIT, UE_LIMIT).to(torch.float32)
    w = build_user_weights_from_scaled_H(H).to(rdtype)
    return H, S, w


def _cast_model(model: torch.nn.Module, dtype: torch.dtype) -> torch.nn.Module:
    """Deep-copy ``model`` and cast every parameter to ``dtype``.

    Complex parameters become ``complex64``/``complex128``; real parameters
    become ``float32``/``float64``.  A plain ``Module.double()`` leaves complex
    tensors untouched, which would hide float32 rounding behind the float64
    permutation check.
    """
    cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    out = copy.deepcopy(model)
    for p in out.parameters():
        p.data = p.data.to(cdtype if p.is_complex() else dtype)
    for b in out.buffers():
        b.data = b.data.to(cdtype if b.is_complex() else dtype)
    return out


def _forward(model, H, S, w):
    return model(H, S, P_max=P_MAX, user_weights=w)


# =========================================================
# Gate-1 checks
# =========================================================
def check_forward_backward(name: str, model, H, S, w) -> None:
    model.train()
    for p in model.parameters():
        p.grad = None

    V = _forward(model, H, S, w)
    assert torch.is_complex(V), f"{name}: output is not complex"
    assert tuple(V.shape) == (B, M, N, K), (
        f"{name}: output shape {tuple(V.shape)} != {(B, M, N, K)}"
    )
    assert torch.isfinite(V).all(), f"{name}: non-finite forward output"

    loss = V.abs().pow(2).sum()
    assert torch.isfinite(loss), f"{name}: non-finite loss"
    loss.backward()

    grads = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad]
    assert grads, f"{name}: model has no trainable parameters"
    missing = [n for n, g in grads if g is None]
    assert not missing, f"{name}: parameters without gradient: {missing}"
    bad = [n for n, g in grads if not torch.isfinite(g).all()]
    assert not bad, f"{name}: non-finite gradients: {bad}"

    model.eval()
    print(
        f"[PASS] {name}: forward/backward finite "
        f"(loss={loss.detach().item():.4e}, {len(grads)} tensors with grads)"
    )


def check_power(name: str, model, H, S, w) -> None:
    model.eval()
    with torch.no_grad():
        V = _forward(model, H, S, w)
    ap_power = V.abs().pow(2).sum(dim=(2, 3))
    worst = float(ap_power.max())
    assert worst <= P_MAX + 1e-6, (
        f"{name}: max per-AP power {worst:.6e} exceeds P_max + 1e-6"
    )
    print(f"[PASS] {name}: max per-AP power {worst:.6e} <= {P_MAX + 1e-6:.6e}")


def check_inactive_links(name: str, model, H, S, w) -> None:
    model.eval()
    with torch.no_grad():
        V = _forward(model, H, S, w)
    inactive = (S.unsqueeze(2) <= 0.5).expand(B, M, N, K)
    assert inactive.any(), f"{name}: test batch has no inactive links"
    worst = float(V[inactive].abs().max())
    assert worst == 0.0, (
        f"{name}: inactive link carries power {worst:.6e} (expected exactly 0)"
    )
    print(f"[PASS] {name}: inactive links exactly zero ({int(inactive.sum())} entries)")


def check_permutation(name: str, model, dtype, tol) -> None:
    H, S, w = _make_batch(dtype)
    trial = _cast_model(model, torch.float64 if dtype == torch.complex128
                        else torch.float32)
    trial.eval()

    g = torch.Generator().manual_seed(7)
    perm = torch.randperm(K, generator=g)
    with torch.no_grad():
        V = _forward(trial, H, S, w)
        Vp = _forward(trial, H[..., perm], S[..., perm], w[..., perm])

    err = float((Vp - V[..., perm]).abs().max())
    assert err < tol, (
        f"{name}: permutation equivariance error {err:.3e} >= {tol:.1e} "
        f"in {str(dtype).split('.')[-1]}"
    )
    print(
        f"[PASS] {name}: permutation equivariance err={err:.3e} "
        f"< {tol:.1e} ({str(dtype).split('.')[-1]})"
    )


def check_checkpoint_roundtrip(name: str, spec, model, root: Path) -> None:
    run_dir = root / name / "run_1" / f"M{M}_K{K}"
    run_dir.mkdir(parents=True, exist_ok=True)

    best_path = run_dir / "best.pt"
    torch.save(
        {
            "step": 0,
            "best_val_wsr": 0.0,
            "model_state_dict": copy.deepcopy(model.state_dict()),
            "optimizer_state_dict": {},
            "args": dict(spec["args"]),
            "K": K,
        },
        best_path,
    )

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        loaded = spec["load"](run_dir, _cf_net(), torch.device("cpu"))
    log = buf.getvalue()
    assert loaded is not None, f"{name}: loader returned None for {run_dir}"
    assert "missing=0, unexpected=0" in log, f"{name}: loader report: {log!r}"

    src = model.state_dict()
    dst = loaded.state_dict()
    assert set(src) == set(dst), f"{name}: state_dict key mismatch"
    max_diff = 0.0
    for key in src:
        diff = float((src[key].cpu() - dst[key].cpu()).abs().max()) \
            if src[key].numel() else 0.0
        max_diff = max(max_diff, diff)
    assert max_diff == 0.0, f"{name}: round-trip max_diff {max_diff:.3e} != 0.0"
    print(f"[PASS] {name}: checkpoint round-trip bit-exact (max_diff=0.0, "
          f"{len(src)} state entries)")


# =========================================================
# Main
# =========================================================
def main() -> None:
    torch.manual_seed(0)

    shutil.rmtree(SMOKE_ROOT, ignore_errors=True)
    assert not SMOKE_ROOT.exists(), f"could not remove stale {SMOKE_ROOT}"

    H32, S32, w32 = _make_batch(torch.complex64)
    print(
        f"[smoke] batch H={tuple(H32.shape)} N={N} K={K} |S|={int(S32.sum())} "
        f"(active links, {S32.numel()} total)"
    )

    cf_net = _cf_net()
    for name, spec in MODEL_SPECS.items():
        model = spec["build"](cf_net, spec["args"], torch.device("cpu"))
        check_forward_backward(name, model, H32, S32, w32)
        check_power(name, model, H32, S32, w32)
        check_inactive_links(name, model, H32, S32, w32)
        check_permutation(name, model, torch.complex64, FLOAT32_TOL)
        check_permutation(name, model, torch.complex128, FLOAT64_TOL)
        check_checkpoint_roundtrip(name, spec, model, SMOKE_ROOT)

    print("PASS smoke_shortlist_baselines")


if __name__ == "__main__":
    main()
