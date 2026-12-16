"""K=30 validation of the journal-style DeepFP update under a fixed 6000-step budget."""
import argparse
import math
import multiprocessing as mp
from pathlib import Path

import torch

from cf_mimo.models.deepfp_journal import JournalDeepFP, fastfp_teacher, gaussian_start
from cf_mimo.paths import RUNS_ROOT
from cf_mimo.training import run_wsr_training
from train_deepfp_cf import build_parser


class Hybrid:
    """Fixed teacher/student starts for the first buffer. No test or validation labels."""
    def __init__(self, device, k):
        self.k = k
        self.train_rng = torch.Generator(device=device).manual_seed(42)
        self.cache = {}
        self.step = 0
        self.validation = False

    def __call__(self, model, h, s, weights, cfg):
        alpha = weights.float()
        if not model.training:
            if not self.validation:
                self.val_rng = torch.Generator(device=h.device).manual_seed(1_000_042)
            self.validation = True
            v0 = gaussian_start(h, s, cfg.P_max, self.val_rng)
        else:
            self.validation = False
            if self.step < 1200:
                # 125 batches per epoch, 10 epochs per buffer. All 8,000 inputs
                # occur exactly once before reuse. Compare full channels on hits.
                ids = [row.tobytes() for row in h[:, 0, 0, :4].contiguous().cpu().numpy()]
                if self.step < 125:
                    assert len(set(ids)) == len(h) and not self.cache.keys() & set(ids)
                    v0 = gaussian_start(h, s, cfg.P_max, self.train_rng)
                    self.target = fastfp_teacher(h, s, alpha, v0, cfg.P_max)
                    for key, item in zip(ids, zip(h.cpu(), v0.cpu(), self.target.cpu())):
                        self.cache[key] = item
                else:
                    hh, vv, tt = zip(*(self.cache[key] for key in ids))
                    assert torch.equal(h.cpu(), torch.stack(hh))
                    v0, self.target = torch.stack(vv).to(h.device), torch.stack(tt).to(h.device)
            else:
                if self.cache:
                    self.cache.clear()
                v0 = gaussian_start(h, s, cfg.P_max, self.train_rng)
        return model(h, s, cfg.P_max, alpha, v0)

    def objective(self, step, v, wsr):
        assert self.step == step
        self.step += 1
        if step < 1200:
            return (v - self.target).abs().square().sum(2).mean()
        return -wsr / self.k


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--K", type=int, required=True, choices=(10, 20, 30, 40, 50))
    p.add_argument("--large", action="store_true")
    cli = p.parse_args()
    tag = "journal_large" if cli.large else "journal"
    a = build_parser().parse_args([])
    a.K_list = [cli.K]
    a.run_dir = str(RUNS_ROOT / "tcom_final_r3" / tag / "run_1")
    (Path(a.run_dir) / f"M50_K{cli.K}").mkdir(exist_ok=False, parents=True)
    a.cf_hidden = 130 if cli.large else 64
    a.cf_init_mode = "gaussian"
    a.teacher_steps, a.supervised_steps = 40, 1200
    a.loss_norm = "MSE then per-user negative WSR"
    a.record_gradient_norm = True
    a.lr = .005
    a.lr_decay_steps = [600] + [1200 + 600 * i for i in range(8)]
    a.lr_decay_scales = [.001/a.lr] + [1e-4 * math.pow(10, -i/7) / a.lr for i in range(8)]
    hybrid = Hybrid("cuda", cli.K)
    def build(args, cfg, device):
        return JournalDeepFP(cfg.N, args.cf_layers, args.cf_hidden).to(device)
    run_wsr_training(a, build, hybrid, model_name="DeepFP", project_outside=False,
                     alpha_dtype=torch.float64, training_objective=hybrid.objective)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
