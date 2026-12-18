"""Train with observed-only inputs and a true-CSI loss. Matched runs share draws."""
import argparse
import math
import time
from argparse import Namespace

import pandas as pd
import torch

from cf_mimo.evaluation.step1 import performance_cores
from cf_mimo.evaluation.step3 import (
    C, OUT, _prepare_weights, build_variant, digest, gen_channel, read_json,
    set_seed, sha, source, store, topology,
)
from cf_mimo.evaluation.supplement import head
from cf_mimo.physics import (
    MIN_DISTANCE_M, PL0_DB, PL_EXP, SHADOWING_STD_DB, cal_weighted_sum_rate,
)
from cf_mimo.physics.estimation import estimate, topk_gain

MIX = (-20, -15, -10)


def panels(k):
    def loss_at(cf):
        ap, ue = [torch.tensor([(p.x, p.y) for p in nodes]) for nodes in (cf.APs, cf.UEs)]
        return PL0_DB + PL_EXP * torch.cdist(ap, ue).clamp_min(MIN_DISTANCE_M).log10()

    path = OUT / f"inputs/train_K{k}.pt"
    if not path.exists():
        loss = []
        for i in range(400):
            cf, _, _ = topology(k, 42000000 + i)
            loss.append(loss_at(cf))
        val = []
        for i in range(100):
            cf, _, _ = topology(k, 1000000 + i)
            for j in range(3):
                torch.manual_seed(2000000 + 10000*i + j)
                val.append(gen_channel(cf, return_beta=True))
        with path.open("xb") as f:
            torch.save((torch.stack(loss), *(torch.stack(x) for x in zip(*val))), f)
    loss, h, beta = torch.load(path, map_location="cpu", weights_only=True)
    store(f"inputs/train_K{k}.json", dict(sha256=sha(path), train_maps=400, first_seed=42000000,
          train_loss_db=digest(loss), validation=digest(h), val_beta=digest(beta)))
    return loss.cuda(), h.cuda(), beta.cuda()


def observe(h, beta, cf, ft, step):
    scale = 1/math.sqrt(cf.noise_power)
    x = h
    if ft:
        g = torch.Generator(device=h.device).manual_seed(5100000 + step)
        idx = (torch.randint(3, (len(h),), generator=g, device=h.device) if step
               else torch.arange(len(h), device=h.device) % 3)
        eta = h.real.new_tensor([10**(d/10) for d in MIX])[idx, None, None, None]
        z = torch.randn(h.shape, generator=g, dtype=h.dtype, device=h.device)
        x = estimate(h, beta, eta, z)
    s = topk_gain(x.abs().square().sum(2), cf.AP_limit, cf.UE_limit)
    return x*scale, s, _prepare_weights(x*scale), h*scale, _prepare_weights(h*scale)


def draw(loss_db, cf, b, step, ft):
    g = torch.Generator(device="cuda").manual_seed(4200000 + step)
    idx = torch.randint(len(loss_db), (b,), generator=g, device="cuda")
    pl = loss_db[idx]
    shadow = torch.randn(pl.shape, device="cuda", generator=g)*SHADOWING_STD_DB
    beta = 10**(-(pl+shadow)/10)
    fading = torch.randn((b, cf.M, cf.N, cf.K), device="cuda", dtype=torch.cfloat, generator=g)
    return observe(beta.unsqueeze(2).sqrt()*fading, beta, cf, ft, step)


def objective(model, cf, data):
    x, s, a, h, true_a = data
    v = head("ska", model, x, s, a, cf.P_max)

    def score(beam):
        rates = cal_weighted_sum_rate(cf, h, beam, s, alpha=true_a, noise_power=1.)
        return rates.sum(1).mean()

    main = score(v)
    if not model.training:
        return main
    layers = model.last_layer_vs[:-1]
    denom = len(layers)*(len(layers)+1)/2
    aux = sum((i+1)*score(u) for i, u in enumerate(layers))/denom
    return -(main + .3*aux), main.detach()


@torch.no_grad()
def validate(model, cf, data, b):
    model.eval()
    n = len(data[0])
    y = sum(objective(model, cf, [x[i:i+b] for x in data])*min(n-i, b) for i in range(0, n, b))
    model.train()
    return float(y/n)


def save_once(path, value):
    tmp = path.with_suffix(".partial")
    torch.save(value, tmp)
    tmp.rename(path)


def train(key):
    root = OUT / "runs" / key
    root.mkdir(parents=True, exist_ok=True)
    if (root/"finished.json").exists():
        assert sha(root/"best.pt") == read_json(root/"finished.json")["sha256"]
        return
    start = time.perf_counter()
    ft = key == "ft"
    k, b, total = (30, 64, 2000) if ft else (60, 32, 3000)
    path = source("L10_K30" if ft else "L4_K30")
    orig = torch.load(path, map_location="cpu", weights_only=False)
    args = Namespace(**orig["args"])
    cf = topology(k, 1000000)[0]
    args.run_dir, args.M, args.K_list = str(root), cf.M, [k]
    args.graph_budget = cf.M if key == "l4_dense" else C
    args.batch_size, args.eval_batch_size, args.steps = b, b, total
    args.lr = 1e-4 if ft else 3e-4
    args.lr_decay_steps = [] if ft else [1000, 1900, 2500]
    args.lr_decay_scales = [] if ft else [.4, .15, .05]
    args.reuse_epochs, args.train_maps_per_buffer, args.train_fades_per_map = 1, 400, None
    args.nmse_db = list(MIX) if ft else []
    print(key, "preparing training and validation channels", flush=True)
    loss, h, beta = panels(k)
    val = observe(h, beta, cf, ft, 0)
    set_seed(42)
    model = build_variant(args, cf, "cuda").train()
    if ft:
        model.load_state_dict(orig["model_state_dict"], strict=True)
    init = digest(torch.nn.utils.parameters_to_vector(model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    param = sum(p.numel()*(1+int(p.is_complex())) for p in model.parameters() if p.requires_grad)
    config = dict(args=vars(args), initial=init, source_sha256=sha(path) if ft else None,
                  params=param, training_fade_seed_base=4200000, estimation_seed_base=5100000)
    store(f"runs/{key}/config.json", config)
    progress = sorted(root.glob("state_*.pt"))
    history, first, elapsed = [], 1, 0.
    if progress:
        raw = torch.load(progress[-1], map_location="cpu", weights_only=False)
        model.load_state_dict(raw["model_state_dict"])
        optimizer.load_state_dict(raw["opt"])
        history = raw["history"]
        first, elapsed = raw["step"]+1, history[-1]["seconds"]
    torch.cuda.reset_peak_memory_stats()
    for step in range(first, total+1):
        for t, scale in zip(args.lr_decay_steps, args.lr_decay_scales):
            if step == t+1:
                optimizer.param_groups[0]["lr"] = args.lr*scale
        optimizer.zero_grad(set_to_none=True)
        data = draw(loss, cf, b, step, ft)
        objective_value, y = objective(model, cf, data)
        objective_value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 200 == 0:
            val_wsr = validate(model, cf, val, b)
            assert math.isfinite(val_wsr)
            row = dict(step=step, train=float(y), validation=val_wsr, loss=float(objective_value.detach()),
                       gradient=float(norm), lr=optimizer.param_groups[0]["lr"],
                       seconds=time.perf_counter()-start+elapsed,
                       peak_mib=torch.cuda.max_memory_allocated()/2**20)
            print(key, row, flush=True)
            history.append(row)
            save_once(root/f"state_{step:04d}.pt", dict(model_state_dict=model.state_dict(),
                      step=step, history=history, opt=optimizer.state_dict()))
    best = max(history, key=lambda r: r["validation"])
    raw = torch.load(root/f"state_{best['step']:04d}.pt", map_location="cpu", weights_only=False)
    if not (root/"best.pt").exists():
        save_once(root/"best.pt", dict(args=vars(args), K=k, step=best["step"],
                  model_state_dict=raw["model_state_dict"]))
    store(f"runs/{key}/history.csv", pd.DataFrame(history))
    store(f"runs/{key}/finished.json", dict(key=key, params=param, steps=total, best=best,
          sha256=sha(root/"best.pt"), minutes=(time.perf_counter()-start+elapsed)/60))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["ft", "matched"])
    phase = parser.parse_args().phase
    performance_cores()
    for key in (["ft"] if phase == "ft" else ["l4_sparse", "l4_dense"]):
        train(key)
        torch.cuda.empty_cache()
