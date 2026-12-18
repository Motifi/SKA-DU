"""Separate empirical panel diagnostics from conditional Monte Carlo."""
import pandas as pd
import torch
from cf_mimo.evaluation.step3 import OUT, LEVELS, read_json, panel, store


def repeated(beta, n=4, repeats=128):
    # Apply the same formula to 128 independent draws per frozen beta.
    # Three sufficient statistics over antennas, links and repeated fades.
    g = torch.Generator().manual_seed(3200042)
    terms = []
    for b in beta.double().split(8):
        shape = (len(b), b.size(1), n*repeats, b.size(2))
        root = b.sqrt().unsqueeze(2)
        x, e = [root*torch.randn(shape, generator=g, dtype=torch.cdouble) for _ in range(2)]
        def dot(a, b):
            return (a.conj()*b).flatten(1).sum(1)
        terms.append(torch.stack((dot(x, x), dot(e, e), dot(x, e)), 1))
    return torch.cat(terms).unbind(1)


def main():
    torch.set_num_threads(1)
    cf, h, _, _, beta, _ = panel(30)
    signal = h.cdouble().abs().square().flatten(1).sum(1)
    variance = cf.N*beta.double().flatten(1).sum(1)
    a, d, c = repeated(beta, cf.N)
    rows = []
    for db in LEVELS[1:]:
        data = read_json(OUT/f"3b/diagnostics/{db}.json")
        eta = data["eta"]
        u, t = 1-eta, (eta*(1-eta))**.5
        error = (eta**2*a + t*t*d - 2*eta*t*c.real).real
        est = (u*u*a + t*t*d + 2*u*t*c.real).real
        cross = u*eta*a - t*t*d - u*t*c + eta*t*c.conj()
        ratio = float((error/a.real).mean())
        corr = float(cross.sum().abs()/(error.sum()*est.sum()).sqrt())
        assert abs(ratio/eta-1)<.02 and corr<.02
        assert data["standardized_relative_deviation"]<.02 and data["standardized"]["correlation"]<.005
        expected = eta**2 + t*t*float((variance/signal).mean())
        row = dict(db=db, eta=eta, raw=data["raw"]["mean_ratio"],
                   raw_relative_pct=100*data["raw_relative_deviation"],
                   raw_ok=data["raw_relative_deviation"]<.02, expected_conditional_on_h=expected,
                   aggregate=data["raw"]["aggregate"], raw_corr=data["raw"]["correlation"],
                   normalized=data["standardized"]["mean_ratio"],
                   normalized_corr=data["standardized"]["correlation"],
                   repeated_ratio=ratio, repeated_corr=corr, repeats=128, seed=3200042)
        rows.append(row)
        print(db, "raw passed", row["raw_ok"], "MC", ratio/eta, corr)
    store("3b/nmse_audit.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    main()
