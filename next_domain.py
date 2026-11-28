"""Next-domain prediction for domain generalization.

Given the gain of a method over a baseline on each of D held-out domains, predicts the range of the
gain on a new domain and the probability that the method beats the baseline there (P(win)).
"""
import itertools
import math

import numpy as np
from scipy import stats

LEVELS = (0.5, 0.8, 0.9, 0.95)


def next_domain(gains, level=0.9):
    g = np.asarray(gains, float)
    D = len(g)
    c = g.std(ddof=1) * math.sqrt(1 + 1 / D)
    h = stats.t.ppf(0.5 + level / 2, D - 1) * c
    p_win = stats.t.cdf(g.mean() / c, D - 1)
    return (g.mean() - h, g.mean() + h), float(p_win)


def zq(level):
    return float(stats.norm.ppf(0.5 + level / 2))


def tq(level, df):
    return float(stats.t.ppf(0.5 + level / 2, df))


_BOOT = {}


def bootstrap_means(x):
    m = len(x)
    if m not in _BOOT:
        _BOOT[m] = np.array(list(itertools.product(range(m), repeat=m)))
    return x[_BOOT[m]].mean(1)


def random_effects(x, v):
    # DerSimonian-Laird estimate of the between-domain variance
    if v is None or len(x) < 3:
        return None
    v = np.maximum(np.asarray(v, float), 1e-8)
    w = 1 / v
    xw = (w * x).sum() / w.sum()
    Q = (w * (x - xw) ** 2).sum()
    C = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (len(x) - 1)) / C) if C > 0 else 0.0
    ws = 1 / (v + tau2)
    return (ws * x).sum() / ws.sum(), math.sqrt(tau2 + 1 / ws.sum() + v.mean()), len(x) - 2


def conformal_contains(x, y, level):
    z = np.append(x, y)
    s = np.abs(z - z.mean())
    return bool(np.mean(s >= s[-1] - 1e-12) > 1 - level)


METHODS = ("seed", "boot", "conf", "meta", "gauss", "tpred")
PROBS = ("seed", "wins", "boot", "meta", "gauss", "tpred")
NAMES = {"seed": "Seed SE", "boot": "Bootstrap over domains", "conf": "Conformal",
         "meta": "Random-effects PI", "gauss": "Gaussian plug-in", "tpred": "Next-domain (t)",
         "wins": "Win count"}


def predict_all(x, v=None, se=None):
    """Intervals, P(gain > 0) and 95% width for every estimator, from m reference gains."""
    x = np.asarray(x, float)
    m = len(x)
    mu, s = x.mean(), x.std(ddof=1)
    sc = s * math.sqrt(1 + 1 / m)
    bm = bootstrap_means(x)
    re = random_effects(x, v)
    iv = {}
    for L in LEVELS:
        lo, hi = np.percentile(bm, [50 * (1 - L), 50 * (1 + L)])
        iv[L] = {"seed": ("pm", mu, zq(L) * se) if se else None,
                 "gauss": ("pm", mu, zq(L) * s),
                 "tpred": ("pm", mu, tq(L, m - 1) * sc),
                 "boot": ("range", lo, hi),
                 "meta": ("pm", re[0], tq(L, re[2]) * re[1]) if re else None,
                 "conf": ("conf", x)}
    pr = {"seed": stats.norm.cdf(mu / se) if se else None,
          "gauss": stats.norm.cdf(mu / sc) if sc > 0 else None,
          "tpred": stats.t.cdf(mu / sc, m - 1) if sc > 0 else None,
          "boot": float(np.mean(bm > 0) + 0.5 * np.mean(bm == 0)),
          "wins": (int((x > 0).sum()) + 1) / (m + 2),
          "meta": stats.t.cdf(re[0] / re[1], re[2]) if re and re[1] > 0 else None}
    w95 = {k: 2 * iv[0.95][k][2] for k in ("seed", "gauss", "tpred", "meta") if iv[0.95][k]}
    w95["boot"] = iv[0.95]["boot"][2] - iv[0.95]["boot"][1]
    if 0.95 > m / (m + 1):
        w95["conf"] = math.inf
    return iv, pr, w95


def contains(spec, y, level):
    if spec is None:
        return None
    if spec[0] == "range":
        return bool(spec[1] - 1e-12 <= y <= spec[2] + 1e-12)
    if spec[0] == "conf":
        return conformal_contains(spec[1], y, level)
    return bool(abs(y - spec[1]) <= spec[2] + 1e-12)


if __name__ == "__main__":
    # CORAL minus ERM on the four OfficeHome domains (DomainBed), in points
    gains = np.array([65.3, 54.4, 76.5, 78.4]) - np.array([61.3, 52.4, 75.8, 76.6])
    (lo, hi), p = next_domain(gains, 0.9)
    print("gains:", np.round(gains, 2))
    print(f"mean gain {gains.mean():+.2f} pp")
    print(f"90% range on a new domain: [{lo:+.2f}, {hi:+.2f}] pp, P(win) = {p:.2f}")
