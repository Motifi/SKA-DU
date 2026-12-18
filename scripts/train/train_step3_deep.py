"""Reuse the paper DeepFP training pipeline, changing only depth and output path."""
import time
import torch
from cf_mimo.evaluation.step1 import performance_cores
from cf_mimo.evaluation.step3 import OUT, read_json, sha, source, store, relative
from cf_mimo.evaluation.supplement import count_params
from cf_mimo.training import run_wsr_training
from train_deepfp_cf import build_parser, build_model, forward_fn


def main():
    root = OUT/"runs/deepfp_deep"
    best = root/"run_1/M50_K30/best.pt"
    if (root/"finished.json").exists():
        assert sha(best) == read_json(root/"finished.json")["sha256"]
        return
    performance_cores()
    depth = read_json(OUT/"3d/choice.json")["depth"]
    args = build_parser().parse_args(["--run_dir", str(root/"run_1"), "--cf_layers",
                                     str(depth), "--K_list", "30"])
    orig = torch.load(source("deepfp_K30"), map_location="cpu", weights_only=False)["args"]
    for name, value in vars(args).items():
        if name not in ("run_dir", "cf_layers") and value != orig[name]:
            raise ValueError(name)
    resume = best.with_name("latest.pt").exists()
    if best.exists() and not resume:
        raise ValueError("Partial DeepFP run without latest checkpoint")
    start = time.perf_counter()
    run_wsr_training(args, build_model, forward_fn, model_name="DeepFP-Deep",
                     project_outside=False, alpha_dtype=torch.float64, fade_seed_stride=10000,
                     resume=resume)
    minutes = (time.perf_counter()-start)/60
    raw = torch.load(best, map_location="cpu", weights_only=False)
    model = build_model(args, None, "cpu")
    model.load_state_dict(raw["model_state_dict"], strict=True)
    params = count_params("deepfp", model)[0]
    store("runs/deepfp_deep/finished.json", dict(key="deepfp_deep", depth=depth, steps=args.steps,
          params=params, minutes=minutes, checkpoint=relative(best), sha256=sha(best),
          best_step=raw.get("global_step", raw.get("step")), resumed=resume))


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn", force=True)
    main()
