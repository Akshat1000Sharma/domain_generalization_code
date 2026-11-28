"""Next-domain prediction under the reference prior compared with proper-prior Bayesian predictives.

tpred     reference prior p(mu, omega) ~ 1/omega (closed-form t)
hier_hc1  random effects with per-domain variances, half-Cauchy(0, 1 pp) prior on tau
hier_hc5  the same with half-Cauchy(0, 5 pp)
nig       Normal-Inverse-Gamma prior centred on zero gain
"""
import argparse
from itertools import combinations

import numpy as np
from scipy import stats

from evaluate import PUBLISHED, parse_tables
from next_domain import LEVELS

TAU = np.concatenate([[0.0], np.geomspace(1e-3, 200.0, 1500)])
DTAU = np.gradient(TAU)
METHODS = ("tpred", "hier_hc1", "hier_hc5", "nig")


def pred_tpred(x, v, y):
    m = len(x)
    sc = x.std(ddof=1) * np.sqrt(1 + 1 / m)
    return stats.t.cdf((y - x.mean()) / sc, m - 1), float(stats.t.cdf(x.mean() / sc, m - 1)), 2 * stats.t.ppf(0.975, m - 1) * sc


def pred_nig(x, v, y, mu0=0.0, k0=1.0, a0=1.0, b0=1.0):
    n, xb = len(x), x.mean()
    kn, an = k0 + n, a0 + n / 2
    mun = (k0 * mu0 + n * xb) / kn
    bn = b0 + 0.5 * ((x - xb) ** 2).sum() + k0 * n * (xb - mu0) ** 2 / (2 * kn)
    sc, nu = np.sqrt(bn * (kn + 1) / (an * kn)), 2 * an
    return stats.t.cdf((y - mun) / sc, nu), float(stats.t.cdf(mun / sc, nu)), 2 * stats.t.ppf(0.975, nu) * sc


def pred_hier(x, v, y, A):
    v = np.maximum(v, 1e-4)
    w = 1.0 / (v[None, :] + TAU[:, None] ** 2)
    sw = w.sum(1)
    mu = (w * x[None, :]).sum(1) / sw
    loglik = 0.5 * np.log(w).sum(1) - 0.5 * np.log(sw) - 0.5 * (w * (x[None, :] - mu[:, None]) ** 2).sum(1)
    lp = loglik + np.log(2 / (np.pi * A * (1 + (TAU / A) ** 2))) + np.log(DTAU)
    p = np.exp(lp - lp.max())
    p /= p.sum()
    sd = np.sqrt(1.0 / sw + TAU ** 2 + v.mean())
    pit = (p[:, None] * stats.norm.cdf((y[None, :] - mu[:, None]) / sd[:, None])).sum(0)
    pwin = float((p * stats.norm.cdf(mu / sd)).sum())

    def cdf(q):
        return float((p * stats.norm.cdf((q - mu) / sd)).sum())

    qs = []
    for target in (0.025, 0.975):
        a, b = mu.min() - 10 * sd.max(), mu.max() + 10 * sd.max()
        for _ in range(60):
            c = 0.5 * (a + b)
            a, b = (c, b) if cdf(c) < target else (a, c)
        qs.append(0.5 * (a + b))
    return pit, pwin, qs[1] - qs[0]


PRED = {"tpred": pred_tpred, "hier_hc1": lambda x, v, y: pred_hier(x, v, y, 1.0),
        "hier_hc5": lambda x, v, y: pred_hier(x, v, y, 5.0), "nig": pred_nig}


def units_published():
    out = []
    for (proto, ds), t in parse_tables(PUBLISHED).items():
        for a, b in combinations(sorted(t["algs"]), 2):
            (xa, sa), (xb, sb) = t["algs"][a], t["algs"][b]
            g, v = xa - xb, sa ** 2 + sb ** 2
            for i in range(len(g)):
                keep = np.arange(len(g)) != i
                out.append({"ds": ds, "x": g[keep], "v": v[keep], "y": np.array([g[i]])})
    return out


def score(units):
    res = {}
    for k in METHODS:
        cov = {L: [] for L in LEVELS}
        widths, pw, ow = [], [], []
        per_ds = {}
        for u in units:
            pit, pwin, width = PRED[k](u["x"], u["v"], u["y"])
            for L in LEVELS:
                hit = np.abs(pit - 0.5) <= L / 2 + 1e-12
                cov[L].extend(hit.tolist())
                per_ds.setdefault((u["ds"], L), []).extend(hit.tolist())
            widths.append(width)
            nz = u["y"] != 0
            pw += [pwin] * int(nz.sum())
            ow += (u["y"][nz] > 0).astype(float).tolist()
        c = {L: float(np.mean(cov[L])) for L in LEVELS}
        dss = sorted({d for d, _ in per_ds})
        res[k] = dict(cov=c, ce=float(np.mean([abs(c[L] - L) for L in LEVELS])), width=float(np.median(widths)),
                      brier=float(np.mean((np.array(pw) - np.array(ow)) ** 2)),
                      ce_ds={d: float(np.mean([abs(np.mean(per_ds[(d, L)]) - L) for L in LEVELS])) for d in dss})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    units = units_published()
    if a.limit:
        units = units[:a.limit]
    res = score(units)
    print(f"{len(units)} held-out predictions from the published tables")
    print(f"{'predictive':10s}" + "".join(f"{int(100 * L):>7d}" for L in LEVELS) + f"{'CE':>8s}{'width':>8s}{'Brier':>8s}  ours better")
    for k in METHODS:
        r = res[k]
        if k == "tpred":
            better = ""
        else:
            d = np.array([r["ce_ds"][s] - res["tpred"]["ce_ds"][s] for s in r["ce_ds"]])
            better = f"{int((d > 0).sum())}/{len(d)}"
        print(f"{k:10s}" + "".join(f"{100 * r['cov'][L]:7.1f}" for L in LEVELS)
              + f"{r['ce']:8.3f}{r['width']:8.1f}{r['brier']:8.3f}  {better}")


if __name__ == "__main__":
    main()
