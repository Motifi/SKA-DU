"""Freeze the archived results and validate the panels before running Step 3."""
from cf_mimo.evaluation.step3 import (
    C, CFG, CORE, LOCK, S2, panel, read_json, relative, sha, source, store,
)


def main():
    protected = {relative(path):sha(path)
                 for root in (S2.parent/"step0_gate", S2.parent/"step1_sparse_graph", S2)
                 for path in root.rglob("*") if path.is_file() and "temp" not in path.relative_to(root).parts}
    protected.update(read_json(S2/"protected.json"))
    store("protected.json", protected)
    keys = ("L4_K30", "L5_K30", "L10_K30", "L10_K50", "gat_K30", "gat_K50",
            "deepfp_K30", "deepfp_K50", "deepfp_large_K30")
    store("source_config.json", dict(config=relative(LOCK), sha256=sha(LOCK), C_STAR=C, seed=42,
          core=CORE, architecture=CFG["variant"], weights={n:relative(source(n)) for n in keys}))
    for k in (30, 10, 20, 40, 50, 60):
        cf, h, s, a, beta, geometry = panel(k)
        assert s.sum(1).max() <= cf.AP_limit and s.sum(2).max() <= cf.UE_limit
        print(k, h.shape, flush=True)


if __name__ == "__main__":
    main()
