# -*- coding: utf-8 -*-
from __future__ import annotations
"""
Train script for:
    Fixed Top-K Association + MLP beamforming (WMMSE-supervised)

Core idea:
    H_scaled + fixed Top-K topology S  -->  MLP  -->  V_pred
    GR-WMMSE(H_scaled, S)              -->  V_tgt
    loss = MSE(V_pred, V_tgt)

Notes:
    - S is built from unscaled H (same as your other training scripts).
    - WMMSE labels are generated on scaled H with noise=1.0 for consistency.
    - Validation is still reported by WSR, so it is comparable with sparse unfolding / MPGNN.

Thin entry point: shared infrastructure lives in common/.
"""

import argparse
import math
from pathlib import Path
from typing import Tuple

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from cf_mimo.baselines import MLPBaseline
from cf_mimo.solvers import grwmmse_solver_fixedS
from cf_mimo.physics import (
    device_select,
    cal_weighted_sum_rate,
)

from cf_mimo.training import (
    set_seed,
    ensure_dir,
    resolve_run_root,
    setup_cuda_flags,
    apply_lr_schedule,
    save_checkpoint,
    MultiMapBuffer,
    make_network_config,
    build_user_weights_from_scaled_H,
    build_topk_batch,
    build_fixed_val_set,
    CSVLogger,
)


# =========================================================
# Labels / loss
# =========================================================
@torch.no_grad()
def build_wmmse_labels_batch(
    H_scaled: torch.Tensor,
    S_hard: torch.Tensor,
    cfg,
    user_weights: torch.Tensor,
    max_iter: int = 50,
    num_restarts: int = 1,
    solver_device: str = "cpu",
) -> torch.Tensor:
    """
    Build WMMSE label V_tgt for each sample independently.

    Args:
        H_scaled:     [B,M,N,K] complex
        S_hard:       [B,M,K] float
        user_weights: [B,K]
        num_restarts: kept for CLI compatibility; the G-R-WMMSE solver
                      performs a single solve (restarts are not supported).
        solver_device: "cpu" or "same_as_model"

    Returns:
        V_tgt: [B,M,N,K] complex64 on H_scaled.device
    """
    B = H_scaled.size(0)
    out = []

    for b in range(B):
        Hb = H_scaled[b]
        Sb = S_hard[b]
        wb = user_weights[b]

        if solver_device == "cpu":
            Hb_solve = Hb.detach().cpu().to(torch.complex128)
            Sb_solve = Sb.detach().cpu().to(torch.float64)
            wb_solve = wb.detach().cpu().to(torch.float64)
        else:
            Hb_solve = Hb.detach().to(torch.complex128)
            Sb_solve = Sb.detach().to(torch.float64)
            wb_solve = wb.detach().to(torch.float64)

        Vb, _ = grwmmse_solver_fixedS(
            H=Hb_solve,
            S=Sb_solve,
            P_max=float(cfg.P_max),
            noise=1.0,  # because H_scaled already uses noise normalization
            max_iter=int(max_iter),
            user_weights=wb_solve,
            V_init=None,
            return_trace=True,
        )

        Vb = Vb.to(torch.complex64)
        out.append(Vb.cpu() if solver_device == "cpu" else Vb)

    V_tgt = torch.stack(out, dim=0)  # [B,M,N,K]
    return V_tgt.to(H_scaled.device, non_blocking=True)


def complex_mse_loss(V_pred: torch.Tensor, V_tgt: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(V_pred.real, V_tgt.real) + F.mse_loss(V_pred.imag, V_tgt.imag)


# =========================================================
# Validation
# =========================================================
@torch.no_grad()
def validate_wsr(
    model,
    H_val_cpu: torch.Tensor,
    cfg,
    device,
    scale_factor: float,
    batch_size: int = 32,
) -> float:
    model.eval()
    total = 0.0
    n = H_val_cpu.size(0)

    for i in range(0, n, batch_size):
        Hb_cpu = H_val_cpu[i:i + batch_size]
        Hb = Hb_cpu.to(device, non_blocking=True)
        Hb = (Hb * scale_factor).to(torch.complex64)

        weights = build_user_weights_from_scaled_H(Hb)
        S_hard_cpu = build_topk_batch(Hb_cpu, cfg)
        S_hard = S_hard_cpu.to(device=device, dtype=Hb.real.dtype)

        V_pred = model(Hb, S_hard, return_aux=False)
        rates = cal_weighted_sum_rate(cfg, Hb, V_pred, S_hard, alpha=weights, noise_power=1.0)
        total += rates.sum(dim=1).sum().item()

    model.train()
    return total / n


@torch.no_grad()
def validate_label_mse(
    model,
    H_val_cpu: torch.Tensor,
    cfg,
    device,
    scale_factor: float,
    batch_size: int = 8,
    wmmse_max_iter: int = 50,
    wmmse_num_restarts: int = 1,
    label_solver_device: str = "cpu",
) -> float:
    """
    Optional expensive validation: compare against WMMSE labels.
    """
    model.eval()
    total_loss = 0.0
    n = H_val_cpu.size(0)

    for i in range(0, n, batch_size):
        Hb_cpu = H_val_cpu[i:i + batch_size]
        Hb = Hb_cpu.to(device, non_blocking=True)
        Hb = (Hb * scale_factor).to(torch.complex64)

        weights = build_user_weights_from_scaled_H(Hb)
        S_hard_cpu = build_topk_batch(Hb_cpu, cfg)
        S_hard = S_hard_cpu.to(device=device, dtype=Hb.real.dtype)

        V_pred = model(Hb, S_hard, return_aux=False)
        V_tgt = build_wmmse_labels_batch(
            H_scaled=Hb,
            S_hard=S_hard,
            cfg=cfg,
            user_weights=weights,
            max_iter=wmmse_max_iter,
            num_restarts=wmmse_num_restarts,
            solver_device=label_solver_device,
        )

        loss = complex_mse_loss(V_pred, V_tgt)
        total_loss += loss.item() * Hb.size(0)

    model.train()
    return total_loss / n


# =========================================================
# Train step
# =========================================================
def train_step_supervised(
    cfg,
    model,
    Hb_scaled: torch.Tensor,
    Hb_unscaled_cpu: torch.Tensor,
    wmmse_max_iter: int,
    wmmse_num_restarts: int,
    label_solver_device: str,
) -> Tuple[torch.Tensor, float, float]:
    """
    Returns:
        loss, train_wsr, label_mse
    """
    weights = build_user_weights_from_scaled_H(Hb_scaled)

    with torch.no_grad():
        S_hard_cpu = build_topk_batch(Hb_unscaled_cpu, cfg)
        S_hard = S_hard_cpu.to(device=Hb_scaled.device, dtype=Hb_scaled.real.dtype)

        V_tgt = build_wmmse_labels_batch(
            H_scaled=Hb_scaled,
            S_hard=S_hard,
            cfg=cfg,
            user_weights=weights,
            max_iter=wmmse_max_iter,
            num_restarts=wmmse_num_restarts,
            solver_device=label_solver_device,
        )

    V_pred = model(Hb_scaled, S_hard, return_aux=False)
    loss = complex_mse_loss(V_pred, V_tgt)

    with torch.no_grad():
        rates = cal_weighted_sum_rate(cfg, Hb_scaled, V_pred, S_hard, alpha=weights, noise_power=1.0)
        train_wsr = rates.sum(dim=1).mean().item()

    return loss, train_wsr, float(loss.item())


# =========================================================
# Main
# =========================================================
def main():
    parser = argparse.ArgumentParser()

    # run
    parser.add_argument("--run_dir", type=str, default="runs/mlp_wmmse")
    parser.add_argument("--run_name", type=str, default=None)

    # scenario
    parser.add_argument("--M", type=int, default=50)
    parser.add_argument("--N", type=int, default=4)
    parser.add_argument("--K_list", type=int, nargs="+", default=[10, 20, 30, 40, 50])

    # network config
    parser.add_argument("--P_max", type=float, default=0.2)
    parser.add_argument("--AP_limit", type=int, default=8)
    parser.add_argument("--UE_limit", type=int, default=4)
    parser.add_argument("--area_size", type=float, default=650.0)
    parser.add_argument("--min_ap_distance", type=float, default=20.0)

    # MLP model
    parser.add_argument("--mlp_hidden", type=int, default=512)
    parser.add_argument("--mlp_depth", type=int, default=3)
    parser.add_argument("--mlp_dropout", type=float, default=0.0)
    parser.add_argument("--input_scale", action="store_true", default=True)
    parser.add_argument("--no_input_scale", dest="input_scale", action="store_false")
    parser.add_argument("--use_residual_init", action="store_true", default=True)
    parser.add_argument("--no_residual_init", dest="use_residual_init", action="store_false")

    # training
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--reuse_epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    # multi-map buffer
    parser.add_argument("--train_maps_per_buffer", type=int, default=100)
    parser.add_argument("--train_fades_per_map", type=int, default=20)

    # validation
    parser.add_argument("--val_maps", type=int, default=50)
    parser.add_argument("--val_fades_per_map", type=int, default=2)
    parser.add_argument("--val_topo_seed_start", type=int, default=1_000_000)
    parser.add_argument("--val_fade_seed_start", type=int, default=2_000_000)
    parser.add_argument("--val_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=500)

    # LR schedule
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lr_decay_steps", type=int, nargs="+", default=[2000, 3500, 4500])
    parser.add_argument("--lr_decay_scales", type=float, nargs="+", default=[0.3, 0.1, 0.03])

    # WMMSE label generation
    parser.add_argument("--wmmse_max_iter", type=int, default=50)
    parser.add_argument("--wmmse_num_restarts", type=int, default=1)
    parser.add_argument("--label_solver_device", type=str, default="cpu", choices=["cpu", "same_as_model"])

    # optional expensive extra validation
    parser.add_argument("--eval_label_mse", action="store_true")
    parser.add_argument("--eval_label_mse_batch_size", type=int, default=8)

    args = parser.parse_args()
    if len(args.lr_decay_steps) != len(args.lr_decay_scales):
        raise ValueError("lr_decay_steps and lr_decay_scales must have the same length.")

    device = device_select()
    set_seed(args.seed)
    setup_cuda_flags(enable_sdp=False)

    if args.run_name is None:
        run_root = resolve_run_root(args.run_dir)
    else:
        run_root = Path(args.run_dir) / args.run_name
        ensure_dir(run_root)

    print(f"All outputs will be saved under: {run_root}")

    for K_users in args.K_list:
        print(f"\n{'=' * 60}")
        print(f"Train MLP-WMMSE with fixed Top-K topology | M={args.M}, K={K_users}")
        print(f"{'=' * 60}\n")

        scenario_dir = run_root / f"M{args.M}_K{K_users}"
        ensure_dir(scenario_dir)

        log_file = scenario_dir / "train_log.csv"
        ckpt_best = scenario_dir / "best.pt"
        ckpt_latest = scenario_dir / "latest.pt"

        cfg = make_network_config(args, K_users)

        noise_power = float(cfg.noise_power)
        scale_factor = 1.0 / math.sqrt(noise_power)

        model = MLPBaseline(
            cf_network=cfg,
            hidden=int(args.mlp_hidden),
            depth=int(args.mlp_depth),
            dropout=float(args.mlp_dropout),
            input_scale=bool(args.input_scale),
            use_residual_init=bool(args.use_residual_init),
            noise_power=1.0,
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
        )
        base_lrs = [float(args.lr) for _ in optimizer.param_groups]

        header = [
            "step", "loss", "train_wsr", "label_mse", "lr",
            "val_wsr", "best_val_wsr"
        ]
        if args.eval_label_mse:
            header.append("val_label_mse")
        logger = CSVLogger(log_file, header, encoding="utf-8")

        # fixed validation set
        _, H_val_cpu = build_fixed_val_set(
            cfg,
            num_workers=args.num_workers,
            val_maps=args.val_maps,
            val_fades_per_map=args.val_fades_per_map,
            val_topo_seed_start=args.val_topo_seed_start,
            val_fade_seed_start=args.val_fade_seed_start,
            fade_seed_stride=1_000,
            scale_factor=scale_factor,
            scenario_dir=scenario_dir,
            file_mode="unscaled",
            reuse_cache=True,
        )

        train_buffer = MultiMapBuffer(
            cfg=cfg,
            maps_per_buffer=args.train_maps_per_buffer,
            fades_per_map=args.train_fades_per_map,
            num_workers=args.num_workers,
        )

        best_val_wsr = float("-inf")
        global_step = 0
        done = False

        while global_step < int(args.steps):
            H_buf_cpu = train_buffer.refill()

            dataset = TensorDataset(H_buf_cpu)
            loader = DataLoader(
                dataset,
                batch_size=int(args.batch_size),
                shuffle=True,
                drop_last=True,
                pin_memory=(device.type == "cuda"),
            )

            for _epoch in range(int(args.reuse_epochs)):
                for (Hb_cpu,) in loader:
                    model.train()

                    cur_lrs = apply_lr_schedule(
                        optimizer=optimizer,
                        base_lrs=base_lrs,
                        global_step=global_step,
                        decay_steps=args.lr_decay_steps,
                        decay_scales=args.lr_decay_scales,
                    )
                    cur_lr = cur_lrs[0]

                    Hb = Hb_cpu.to(device, non_blocking=True)
                    Hb = (Hb * scale_factor).to(torch.complex64)

                    loss, train_wsr, label_mse = train_step_supervised(
                        cfg=cfg,
                        model=model,
                        Hb_scaled=Hb,
                        Hb_unscaled_cpu=Hb_cpu,
                        wmmse_max_iter=int(args.wmmse_max_iter),
                        wmmse_num_restarts=int(args.wmmse_num_restarts),
                        label_solver_device=str(args.label_solver_device),
                    )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                    global_step += 1

                    do_val = (global_step == 1) or (global_step % int(args.val_every) == 0)
                    do_save = (global_step % int(args.save_every) == 0)

                    if do_val:
                        val_wsr = validate_wsr(
                            model=model,
                            H_val_cpu=H_val_cpu,
                            cfg=cfg,
                            device=device,
                            scale_factor=scale_factor,
                            batch_size=int(args.eval_batch_size),
                        )

                        extra_val_label_mse = None
                        if args.eval_label_mse:
                            extra_val_label_mse = validate_label_mse(
                                model=model,
                                H_val_cpu=H_val_cpu,
                                cfg=cfg,
                                device=device,
                                scale_factor=scale_factor,
                                batch_size=int(args.eval_label_mse_batch_size),
                                wmmse_max_iter=int(args.wmmse_max_iter),
                                wmmse_num_restarts=int(args.wmmse_num_restarts),
                                label_solver_device=str(args.label_solver_device),
                            )

                        if val_wsr > best_val_wsr:
                            best_val_wsr = val_wsr
                            save_checkpoint(
                                ckpt_best, model, optimizer, global_step, best_val_wsr, args, K_users
                            )

                        msg = (
                            f"[train] Step {global_step:5d} | "
                            f"TrainWSR {train_wsr:.2f} | "
                            f"Loss {loss.item():.4f} | "
                            f"LabelMSE {label_mse:.4f} | "
                            f"LR {cur_lr:.1e} | "
                            f"ValWSR {val_wsr:.2f} | "
                            f"Best {best_val_wsr:.2f}"
                        )
                        if extra_val_label_mse is not None:
                            msg += f" | ValLabelMSE {extra_val_label_mse:.4f}"
                        print(msg)

                        row = [
                            global_step,
                            f"{loss.item():.6f}",
                            f"{train_wsr:.4f}",
                            f"{label_mse:.6f}",
                            f"{cur_lr:.2e}",
                            f"{val_wsr:.4f}",
                            f"{best_val_wsr:.4f}",
                        ]
                        if args.eval_label_mse:
                            row.append(f"{extra_val_label_mse:.6f}")
                        logger.append(row)

                    if do_save:
                        save_checkpoint(
                            ckpt_latest, model, optimizer, global_step, best_val_wsr, args, K_users
                        )

                    if global_step >= int(args.steps):
                        done = True
                        break

                if done:
                    break

        train_buffer.close()
        save_checkpoint(
            ckpt_latest, model, optimizer, global_step, best_val_wsr, args, K_users
        )
        print(f"Done K={K_users}. Best Val WSR = {best_val_wsr:.4f}")

    print("\nAll K values trained successfully.")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
