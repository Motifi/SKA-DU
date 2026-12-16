# -*- coding: utf-8 -*-
"""
cf_mimo/training/engine.py

Parameterized -WSR training loop shared by the SKA-DU, sparse unfolding,
serving-only, dense-graph, DUDNN and DeepFP-CF training entries.

Per-script differences are absorbed by hooks:
  - build_model(args, cfg, device) -> model
  - forward_fn(model, Hb_scaled, S, weights, cfg) -> V | (V, extra_loss)
      (also decides whether the model itself applies mask + power projection)
  - project_outside: whether to apply _per_ap_leq_norm_B(_mask_by_S_B(V,S))
    AFTER the forward pass (kept exactly as each script historically did it)
  - alpha_dtype: optional dtype cast for the WSR user-weights (GCN uses f64)

Checkpoint / resume (added 2026-09):
  run_wsr_training(..., resume=True, resume_from=<path|None>) restores
  model / optimizer / global_step / best_val from <scenario_dir>/latest.pt (or
  the path given by resume_from) and continues to exactly args.steps total
  optimizer steps. See _try_load_resume_state for the exact semantics and the
  step-exact-vs-bit-exact honesty boundary.
"""

from __future__ import annotations

import math
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader, TensorDataset

from cf_mimo.physics import (
    device_select,
    cal_weighted_sum_rate,
    _mask_by_S_B,
    _per_ap_leq_norm_B,
)

from cf_mimo.training.data import (
    MultiMapBuffer,
    build_fixed_val_set,
    build_topk_batch,
    build_user_weights_from_scaled_H,
    make_network_config,
)
from cf_mimo.training.infra import (
    TIMING_LOG_HEADER,
    TRAIN_LOG_HEADER,
    CSVLogger,
    apply_lr_schedule,
    ensure_dir,
    resolve_run_root,
    save_checkpoint,
    set_seed,
    setup_cuda_flags,
)


@torch.no_grad()
def evaluate_wsr(
    model: torch.nn.Module,
    forward_fn: Callable,
    H_val_scaled_cpu: torch.Tensor,
    H_val_unscaled_cpu: torch.Tensor,
    cfg,
    device: torch.device,
    project_outside: bool,
    alpha_dtype: Optional[torch.dtype] = None,
    batch_size: int = 64,
) -> float:
    model.eval()

    total_wsr = 0.0
    n = H_val_scaled_cpu.size(0)

    for i in range(0, n, batch_size):
        Hb = H_val_scaled_cpu[i:i + batch_size].to(device)
        Hb_unscaled = H_val_unscaled_cpu[i:i + batch_size].cpu()

        weights = build_user_weights_from_scaled_H(Hb)

        S_match_cpu = build_topk_batch(Hb_unscaled, cfg)
        S_match = S_match_cpu.to(device=device, dtype=Hb.real.dtype)

        V, _ = _unpack_forward(forward_fn(model, Hb, S_match, weights, cfg))

        if project_outside:
            V = _per_ap_leq_norm_B(_mask_by_S_B(V, S_match), cfg.P_max)

        alpha = weights if alpha_dtype is None else weights.to(alpha_dtype)
        rates = cal_weighted_sum_rate(
            cfg,
            Hb,
            V,
            S_match,
            alpha=alpha,
            noise_power=1.0,
        )

        total_wsr += rates.sum(dim=1).sum().item()

    model.train()
    return total_wsr / max(n, 1)


def _unpack_forward(out):
    """forward_fn may return V or (V, extra_loss)."""
    if isinstance(out, tuple):
        return out[0], out[1]
    return out, None


# args keys that MUST agree between the interrupted run and the resumed run for
# the restore to be meaningful (the scenario geometry and the buffer/batching
# that define steps_per_cycle). A mismatch is warned about, not fatal: resuming
# with a different --steps is legitimate.
_RESUME_CRITICAL_ARGS = (
    "M", "N", "K_list", "AP_limit", "UE_limit", "P_max", "seed",
    "steps", "batch_size", "train_maps_per_buffer", "train_fades_per_map",
    "reuse_epochs", "lr", "weight_decay", "max_grad_norm", "n_layers",
    "val_maps", "val_fades_per_map", "val_topo_seed_start", "val_fade_seed_start",
    "prune_mode", "graph_edge_mode", "graph_random_seed",
)


def _resolve_resume_path(resume_from, ckpt_latest: Path, args, K_users: int) -> Optional[Path]:
    """
    Where to look for a resume checkpoint for this scenario.

    resume_from=None            -> <scenario_dir>/latest.pt
    resume_from=<run root dir>  -> <dir>/M{M}_K{K}/latest.pt
    resume_from=<ckpt file>     -> that file (used only for the K it stores)
    """
    if resume_from:
        p = Path(resume_from)
        if p.is_dir():
            p = p / f"M{args.M}_K{K_users}" / "latest.pt"
        if not p.exists():
            raise FileNotFoundError(
                f"[resume] --resume_from does not exist: {p} (expected a checkpoint "
                f"file, or a run root dir containing M{args.M}_K{K_users}/latest.pt)"
            )
        return p
    return ckpt_latest if ckpt_latest.exists() else None


def _try_load_resume_state(
    resume_from,
    ckpt_latest: Path,
    scenario_dir: Path,
    args,
    K_users: int,
):
    """
    Load the resume checkpoint for one scenario and return
    (ckpt, path, start_cycle, step_in_cycle) or None if there is nothing to
    resume from (no checkpoint, or the checkpoint belongs to another K).

    HONESTY BOUNDARY -- step-exact, NOT bit-exact:
      Restored exactly: model weights, optimizer state, global_step, best_val,
      and the resume bookkeeping (the resumed_from event list).
      NOT restored: the training data buffer. MultiMapBuffer.refill() draws
      fresh random topology/fade seeds each cycle, so after a resume the sample
      ordering and the RNG stream differ from an uninterrupted run of the same
      length. The two runs therefore do NOT produce identical weights; they are
      comparable, not reproducible. Resuming is meant to survive crashes, not
      to reproduce a run bit-for-bit.
    """
    path = _resolve_resume_path(resume_from, ckpt_latest, args, K_users)
    if path is None:
        return None

    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    ckpt_K = ckpt.get("K")
    if ckpt_K is not None and int(ckpt_K) != int(K_users):
        print(
            f"[resume] skipping {path}: checkpoint was trained with K={ckpt_K}, "
            f"this scenario is K={K_users}."
        )
        return None

    return ckpt, path


def _warn_on_arg_mismatch(ckpt_args, args, path: Path) -> None:
    """Loudly list hyper-parameters that changed since the checkpoint was written."""
    if not isinstance(ckpt_args, dict):
        return
    mismatches = []
    for key in _RESUME_CRITICAL_ARGS:
        if key not in ckpt_args:
            continue
        old, new = ckpt_args[key], getattr(args, key, None)
        if old != new:
            mismatches.append(f"{key}: checkpoint={old!r} now={new!r}")
    if mismatches:
        print(
            f"[resume] WARNING: {path.name} was written with different settings; "
            f"the step/cycle mapping below assumes the CURRENT values:"
        )
        for m in mismatches:
            print(f"[resume]   - {m}")


def _resume_hint(run_root_base: str, run_root: Path, args) -> str:
    """
    Track down a resumable run_i/<scenario>/latest.pt for --run_dir <base>.

    --run_dir <base> auto-increments to the next run_i, so a plain
    `--run_dir runs/<name> --resume` would silently start a FRESH run_2 next to the
    crashed run_1. Point the user at the explicit path instead.
    """
    try:
        base = Path(run_root_base)
        if not base.is_dir():
            return ""
        candidates = sorted(
            (p for p in base.iterdir() if p.is_dir() and p.name.startswith("run_")),
            key=lambda p: int(p.name[4:]) if p.name[4:].isdigit() else -1,
        )
    except Exception:
        return ""
    for cand in reversed(candidates):
        if cand.resolve() == Path(run_root).resolve():
            continue
        missing = [
            f"M{args.M}_K{K}" for K in args.K_list
            if not (cand / f"M{args.M}_K{K}" / "latest.pt").exists()
        ]
        if not missing:
            return (
                f"\n[resume] HINT: {cand} already holds latest.pt for every K in "
                f"--K_list. To continue it, pass the explicit run dir:\n"
                f"[resume]   --run_dir {cand} --resume"
            )
    return ""


def run_wsr_training(
    args,
    build_model: Callable,
    forward_fn: Callable,
    *,
    model_name: str,
    project_outside: bool,
    alpha_dtype: Optional[torch.dtype] = None,
    fade_seed_stride: int = 10_000,
    val_reuse_cache: bool = False,
    resume: bool = False,
    resume_from: Optional[str] = None,
    training_objective: Optional[Callable] = None,
):
    """
    Full multi-K training loop (buffer-refill style) maximizing WSR.

    resume / resume_from (default OFF, opt-in):
      When resume=True, each per-K scenario restores model + optimizer +
      global_step + best_val from latest.pt (or from resume_from, see
      _resolve_resume_path) and continues the run until exactly args.steps
      optimizer steps have been performed IN TOTAL (restored ones included).

      start_cycle = global_step // steps_per_cycle, step_in_cycle =
      global_step % steps_per_cycle. Cycles before start_cycle are skipped
      entirely; inside start_cycle the buffer is refilled fresh and the first
      step_in_cycle batches are consumed from the DataLoader WITHOUT any
      forward/backward/optimizer step, so the loop resumes at the exact step.

      HONESTY BOUNDARY -- this is step-exact, NOT bit-exact. Model weights,
      optimizer state, global_step, best_val and the resume bookkeeping are
      restored exactly, but the data buffer is refilled fresh after a resume,
      so the sample ordering (and the RNG stream) from that point on differs
      from an uninterrupted run of the same length. Two runs reaching step N
      via different resume points are comparable, not identical. A short note
      saying so is printed when a resume happens.

      NOTE: `--run_dir <base>` auto-increments to the next run_i, so to resume
      a crashed run you must pass the explicit run dir, e.g.
      `--run_dir runs/p1_x/run_1 --resume` (the loop prints a hint otherwise).

      Checkpoints carry provenance (code_version / saved_at / cycle_idx /
      step_in_cycle / resumed_from) and each scenario dir gets a timing.csv.
    """
    if len(args.lr_decay_steps) != len(args.lr_decay_scales):
        raise ValueError("lr_decay_steps and lr_decay_scales must have the same length.")

    set_seed(args.seed)
    device = device_select()
    setup_cuda_flags(enable_sdp=True)

    run_root = resolve_run_root(args.run_dir)
    print(f"[RunDir] Saving to: {run_root}")

    for K_users in args.K_list:
        print("\n" + "=" * 60)
        print(f"Starting {model_name} training for M={args.M}, K={K_users}")
        print("=" * 60 + "\n")

        scenario_dir = run_root / f"M{args.M}_K{K_users}"
        ensure_dir(scenario_dir)

        log_csv = scenario_dir / "train_log.csv"
        timing_csv = scenario_dir / "timing.csv"
        ckpt_best = scenario_dir / "best.pt"
        ckpt_latest = scenario_dir / "latest.pt"

        cfg = make_network_config(args, K_users)

        noise_power = float(cfg.noise_power)
        scale_factor = 1.0 / math.sqrt(noise_power)

        model = build_model(args, cfg, device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        base_lrs = [args.lr]

        # -------------------------------------------------
        # fixed validation set
        # -------------------------------------------------
        H_val_scaled_cpu, H_val_unscaled_cpu = build_fixed_val_set(
            cfg,
            num_workers=args.num_workers,
            val_maps=args.val_maps,
            val_fades_per_map=args.val_fades_per_map,
            val_topo_seed_start=args.val_topo_seed_start,
            val_fade_seed_start=args.val_fade_seed_start,
            fade_seed_stride=fade_seed_stride,
            scale_factor=scale_factor,
            scenario_dir=scenario_dir,
            file_mode="pair",
            reuse_cache=val_reuse_cache,
        )

        # -------------------------------------------------
        # train buffer
        # -------------------------------------------------
        train_buffer = MultiMapBuffer(
            cfg,
            maps_per_buffer=args.train_maps_per_buffer,
            fades_per_map=args.train_fades_per_map,
            num_workers=args.num_workers,
        )

        samples_per_buffer = args.train_maps_per_buffer * args.train_fades_per_map
        steps_per_cycle = max(1, (samples_per_buffer // args.batch_size) * args.reuse_epochs)
        num_cycles = math.ceil(args.steps / steps_per_cycle)

        # -------------------------------------------------
        # resume (opt-in): restore model / optimizer / step / best_val
        # -------------------------------------------------
        resume_state = _try_load_resume_state(
            resume_from, ckpt_latest, scenario_dir, args, K_users
        ) if resume else None

        logger = CSVLogger(log_csv, TRAIN_LOG_HEADER, append=resume_state is not None)
        timing_logger = CSVLogger(
            timing_csv, TIMING_LOG_HEADER, append=resume_state is not None
        )

        best_val = float("-inf")
        global_step = 0
        start_cycle = 0
        step_in_cycle = 0
        resumed_from = None

        if resume_state is not None:
            ckpt, resume_path = resume_state
            _warn_on_arg_mismatch(ckpt.get("args"), args, resume_path)

            model.load_state_dict(ckpt["model_state_dict"])
            if ckpt.get("optimizer_state_dict") is not None:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])

            global_step = int(ckpt.get("step") or 0)
            best_val = float(ckpt.get("best_val_wsr", float("-inf")))

            prev_events = ckpt.get("resumed_from")
            resumed_from = list(prev_events) if isinstance(prev_events, list) else []
            resumed_from.append({
                "at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "step": global_step,
                "from": str(resume_path),
                "K": int(K_users),
            })

            start_cycle = global_step // steps_per_cycle
            step_in_cycle = global_step % steps_per_cycle

            print(
                f"[resume] restored step={global_step} "
                f"(cycle {start_cycle + 1}/{num_cycles}, step_in_cycle {step_in_cycle}) "
                f"best_val={best_val:.4f} from {resume_path}"
            )
            stored_cycle = ckpt.get("cycle_idx")
            stored_in_cycle = ckpt.get("step_in_cycle")
            if stored_cycle is not None or stored_in_cycle is not None:
                print(
                    f"[resume] checkpoint bookkeeping: cycle_idx={stored_cycle} "
                    f"step_in_cycle={stored_in_cycle} "
                    f"(recomputed from step: cycle {start_cycle + 1}, "
                    f"step_in_cycle {step_in_cycle})"
                )
            print(
                "[resume] NOTE: step-exact, NOT bit-exact. Model/optimizer/step/best "
                "are restored exactly, but the data buffer is refilled fresh, so the "
                "sample ordering after this point differs from an uninterrupted run. "
                "Expect comparable, not identical, results."
            )
            if global_step >= args.steps:
                print(
                    f"[resume] checkpoint is already at step {global_step} >= "
                    f"--steps {args.steps}; nothing left to train for K={K_users}."
                )

        if resume and resume_state is None:
            print(
                f"[resume] WARNING: --resume was given but no checkpoint found at "
                f"{log_csv.parent / 'latest.pt'}; starting K={K_users} from scratch "
                f"(step 0)."
                + _resume_hint(args.run_dir, run_root, args)
            )

        val_seconds_cumulative = 0.0
        last_cycle_idx = None
        last_step_in_cycle = None
        done = False

        for cycle in range(num_cycles):
            if done:
                break
            if cycle < start_cycle:
                # already trained in a previous process; do not re-run these steps
                continue

            print(f"\n=== Cycle {cycle + 1}/{num_cycles} (K={K_users}) ===")
            cycle_t0 = time.perf_counter()

            refill_t0 = time.perf_counter()
            H_buf_unscaled_cpu = train_buffer.refill().to(torch.complex64)
            H_buf_scaled = (H_buf_unscaled_cpu.to(device) * scale_factor).to(torch.complex64)
            refill_seconds = time.perf_counter() - refill_t0

            dataset = TensorDataset(H_buf_scaled, H_buf_unscaled_cpu)
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=True,
                drop_last=True,
            )

            step_start = global_step
            # On the resume cycle, consume (but do not train on) the first
            # step_in_cycle batches of the freshly refilled buffer so that the
            # optimizer step counter lands exactly where it left off.
            skip_batches = step_in_cycle if cycle == start_cycle else 0
            batches_seen = 0
            val_seconds_cycle = 0.0

            for _ in range(args.reuse_epochs):
                for Hb_scaled, Hb_unscaled_cpu in loader:
                    if batches_seen < skip_batches:
                        batches_seen += 1
                        continue
                    batches_seen += 1

                    Hb_scaled = Hb_scaled.to(device)
                    Hb_unscaled_cpu = Hb_unscaled_cpu.cpu()

                    weights = build_user_weights_from_scaled_H(Hb_scaled)

                    lrs = apply_lr_schedule(
                        optimizer,
                        base_lrs,
                        global_step,
                        args.lr_decay_steps,
                        args.lr_decay_scales,
                    )

                    with torch.no_grad():
                        S_match_cpu = build_topk_batch(Hb_unscaled_cpu, cfg)
                        S_match = S_match_cpu.to(device=device, dtype=Hb_scaled.real.dtype)

                    model.train()
                    V, extra_loss = _unpack_forward(
                        forward_fn(model, Hb_scaled, S_match, weights, cfg)
                    )
                    # captured before evaluate_wsr so it reflects this training step
                    gate_stats_line = getattr(model, "last_gate_stats_line", None)

                    if project_outside:
                        V = _per_ap_leq_norm_B(_mask_by_S_B(V, S_match), cfg.P_max)

                    alpha = weights if alpha_dtype is None else weights.to(alpha_dtype)
                    rates = cal_weighted_sum_rate(
                        cfg,
                        Hb_scaled,
                        V,
                        S_match,
                        alpha=alpha,
                        noise_power=1.0,
                    )

                    wsr_b = rates.sum(dim=1)
                    wsr_mean = wsr_b.mean()
                    loss = -wsr_mean
                    if training_objective is not None:
                        # A staged objective may replace the loss during training only.
                        # Validation and checkpoint selection always use held-out WSR.
                        loss = training_objective(global_step, V, wsr_mean)
                    if extra_loss is not None:
                        loss = loss + extra_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()

                    if args.max_grad_norm > 0:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=args.max_grad_norm,
                        )
                        if getattr(args, "record_gradient_norm", False):
                            # Read the existing pre-clip norm, without a second pass over parameters.
                            norm = grad_norm.item()
                            if not (0 <= norm < float("inf")):
                                raise FloatingPointError(f"Invalid gradient at step {global_step + 1}")
                            with (scenario_dir / "gradient_norm.csv").open("a", encoding="utf-8") as trace:
                                if global_step == 0:
                                    trace.write("step,pre_clip_l2\n")
                                trace.write(f"{global_step + 1},{norm}\n")

                    optimizer.step()
                    global_step += 1

                    if (global_step % args.val_every == 0) or (global_step == 1):
                        val_t0 = time.perf_counter()
                        val_wsr = evaluate_wsr(
                            model=model,
                            forward_fn=forward_fn,
                            H_val_scaled_cpu=H_val_scaled_cpu,
                            H_val_unscaled_cpu=H_val_unscaled_cpu,
                            cfg=cfg,
                            device=device,
                            project_outside=project_outside,
                            alpha_dtype=alpha_dtype,
                            batch_size=args.eval_batch_size,
                        )
                        val_seconds_cycle += time.perf_counter() - val_t0

                        if val_wsr > best_val:
                            best_val = val_wsr
                            save_checkpoint(
                                ckpt_best,
                                model=model,
                                optimizer=optimizer,
                                step=global_step,
                                best_val_wsr=best_val,
                                args=args,
                                K_users=K_users,
                                cycle_idx=cycle + 1,
                                step_in_cycle=global_step - cycle * steps_per_cycle,
                                resumed_from=resumed_from,
                            )

                        print(
                            f"[train] Step {global_step:5d} | "
                            f"TrainWSR {wsr_mean.item():.2f} | "
                            f"Loss {loss.item():.4f} | "
                            f"LR {lrs[0]:.1e} | "
                            f"Val {val_wsr:.2f} | "
                            f"Best {best_val:.2f}"
                            + (f" | {gate_stats_line}" if gate_stats_line else "")
                        )

                        logger.append([
                            global_step,
                            f"{wsr_mean.item():.4f}",
                            f"{loss.item():.4f}",
                            f"{lrs[0]:.2e}",
                            f"{val_wsr:.4f}",
                            f"{best_val:.4f}",
                            args.train_maps_per_buffer,
                            args.train_fades_per_map,
                            args.val_maps,
                            args.val_fades_per_map,
                        ])

                    if global_step % args.save_every == 0:
                        save_checkpoint(
                            ckpt_latest,
                            model=model,
                            optimizer=optimizer,
                            step=global_step,
                            best_val_wsr=best_val,
                            args=args,
                            K_users=K_users,
                            cycle_idx=cycle + 1,
                            step_in_cycle=global_step - cycle * steps_per_cycle,
                            resumed_from=resumed_from,
                        )

                    if global_step >= args.steps:
                        done = True
                        break

                if done:
                    break

            # -------------------------------------------------
            # per-cycle timing (separate file; train_log.csv is untouched)
            # -------------------------------------------------
            cycle_wall = time.perf_counter() - cycle_t0
            val_seconds_cumulative += val_seconds_cycle
            steps_in_cycle = global_step - step_start
            train_seconds = max(0.0, cycle_wall - refill_seconds - val_seconds_cycle)
            sec_per_step = train_seconds / steps_in_cycle if steps_in_cycle > 0 else 0.0

            timing_logger.append([
                cycle + 1,
                step_start,
                global_step,
                f"{cycle_wall:.3f}",
                steps_in_cycle,
                f"{sec_per_step:.4f}",
                f"{refill_seconds:.3f}",
                f"{val_seconds_cumulative:.3f}",
            ])
            print(
                f"[timing] cycle {cycle + 1}/{num_cycles}: wall {cycle_wall:.1f}s "
                f"(refill {refill_seconds:.1f}s, val {val_seconds_cycle:.1f}s, "
                f"train {train_seconds:.1f}s) | {steps_in_cycle} steps | "
                f"{sec_per_step:.3f} s/step"
            )

            last_cycle_idx = cycle + 1
            last_step_in_cycle = global_step - cycle * steps_per_cycle

        train_buffer.close()

        save_checkpoint(
            ckpt_latest,
            model=model,
            optimizer=optimizer,
            step=global_step,
            best_val_wsr=best_val,
            args=args,
            K_users=K_users,
            cycle_idx=last_cycle_idx,
            step_in_cycle=last_step_in_cycle,
            resumed_from=resumed_from,
        )

        print(f"Training finished for M={args.M}, K={K_users}. Best Val WSR: {best_val:.2f}")

    print("\nAll K values trained successfully.")
