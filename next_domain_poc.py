"""Next-Domain Prediction: proof of concept.

Supplementary code for "Predicting the Next Domain: Finite-Sample Predictive Inference for Domain
Generalization" (CVPR 2027 submission). A compact, self-contained re-implementation of the method,
its theory and its evaluation, written so that every claim can be checked in a few minutes on a CPU.
It is not the analysis code that produced the paper's numbers, but it reproduces those that depend
only on published tables, and replicates the unseen-domain test on a synthetic domain population.

  Part 1  Next-Domain Prediction (Algorithm 1), applied to one published comparison (Fig. 1).
  Part 2  Monte Carlo checks of Theorem 1, Propositions 1-2, Corollary 1 and Supp. I.
  Part 3  The published per-domain tables of DomainBed v1, the current DomainBed release, SWAD and
          DiWA (embedded at the end of this file), scored with the leave-one-domain-out test against
          the five baselines of Supp. F, and used for the applications of Sec. 7.
  Part 4  A synthetic replica of the pre-registered unseen-domain test: a population of exchangeable
          domains, five DG methods trained leave-one-domain-out on four-domain benchmarks, and the
          predictions scored on the domains outside each benchmark under a decision rule that is
          fixed, and hashed, before any training.

Usage:     python next_domain_poc.py [--quick] [--workers N] [--skip-training]
Requires:  Python >= 3.9, numpy, scipy; torch (CPU build) for Part 4 only. No GPU, no network access.
Runtime:   on a laptop CPU, about 3 min with 4 workers and 10 min with one (--quick: under a minute).
           Results do not depend on --workers; Part 4 is deterministic for a given torch build.
Output:    printed only. The script reads no files and writes no files.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
from scipy import stats

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

LEVELS = (0.5, 0.8, 0.9, 0.95)
Z95 = float(stats.norm.ppf(0.975))


# =============================================================================================
# Part 1. Next-Domain Prediction and the baselines of Supp. F
# =============================================================================================

def next_domain(gains, level=0.9):
    """Algorithm 1: next-domain range at `level` and P(win), from one measured gain per domain."""
    g = np.asarray(gains, float); D = len(g)
    sc = g.std(ddof=1) * np.sqrt(1 + 1 / D)
    h = stats.t.ppf(0.5 + level / 2, D - 1) * sc
    p_win = stats.t.cdf(g.mean() / sc, D - 1)
    return (g.mean() - h, g.mean() + h), p_win


@lru_cache(maxsize=None)
def zq(level):
    return float(stats.norm.ppf(0.5 + level / 2))


@lru_cache(maxsize=None)
def tq(level, df):
    return float(stats.t.ppf(0.5 + level / 2, df))


INTERVALS = ("seed", "boot", "conf", "meta", "gauss", "tpred")
PROBS = ("seed", "wins", "boot", "meta", "gauss", "tpred")
LABEL = {"seed": "Seed SE (DomainBed)", "boot": "Bootstrap over domains", "conf": "Conformal prediction",
         "meta": "Random-effects PI", "gauss": "Gaussian plug-in", "tpred": "Next-Domain Prediction",
         "wins": "Win count (k+1)/(m+2)"}
_BOOT_INDEX = {}


def bootstrap_means(x):
    """Means of all m^m resamples of the m reference domains (exact percentile bootstrap)."""
    m = len(x)
    if m not in _BOOT_INDEX:
        _BOOT_INDEX[m] = np.array(list(itertools.product(range(m), repeat=m)))
    return x[_BOOT_INDEX[m]].mean(1)


def random_effects(x, v):
    """DerSimonian-Laird random-effects prediction (Higgins et al., 2009), targeting a measured gain."""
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
    """Full conformal prediction for exchangeable scalars with the |value - mean| score."""
    z = np.append(x, y)
    s = np.abs(z - z.mean())
    return bool(np.mean(s >= s[-1] - 1e-12) > 1 - level)


def predict_all(x, v=None, se=None):
    """Intervals at every level, P(gain > 0) and 95% width for every method, from m reference gains."""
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


def loo_test(cells):
    """Sec. 6.1-6.2: every domain of every comparison is predicted from the other D - 1 gains."""
    cov = {p: {L: [] for L in LEVELS} for p in INTERVALS}
    cov_ds = {p: defaultdict(list) for p in INTERVALS}
    width = {p: [] for p in INTERVALS}
    prob, outcome, gauss_pred = {p: [] for p in PROBS}, [], []
    for c in cells:
        g, D = c["g"], len(c["g"])
        for d in range(D):
            keep = np.arange(D) != d
            x, m = g[keep], D - 1
            if "var" in c:
                v = c["var"][keep]
                se = math.sqrt(v.sum()) / m
            else:
                ps = c["perseed"][keep]
                S = ps.shape[1]
                se = ps.mean(0).std(ddof=1) / math.sqrt(S)
                v = ps.var(1, ddof=1) / S
            iv, pr, w95 = predict_all(x, v, se)
            for p in INTERVALS:
                for L in LEVELS:
                    h = contains(iv[L][p], g[d], L)
                    if h is not None:
                        cov[p][L].append(h)
                        cov_ds[p][(c["ds"], L)].append(h)
                if p in w95:
                    width[p].append(w95[p])
            gauss_pred.append(2 * stats.t.cdf(Z95 / math.sqrt(1 + 1 / m), m - 1) - 1)
            if g[d] != 0 and all(pr[p] is not None and np.isfinite(pr[p]) for p in PROBS):
                for p in PROBS:
                    prob[p].append(pr[p])
                outcome.append(float(g[d] > 0))
    return cov, cov_ds, width, prob, np.array(outcome), float(np.mean(gauss_pred))


def tstat(x):
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / math.sqrt(len(x)))) if len(x) > 1 and sd > 0 else float("nan")


def summarise(cov, cov_ds, width):
    """Coverage, calibration error (CE) and median width per method, plus the dataset-level test."""
    out = {}
    for p in INTERVALS:
        if not cov[p][0.95]:
            continue
        cv = {L: float(np.mean(cov[p][L])) for L in LEVELS}
        out[p] = dict(cov=cv, ce=float(np.mean([abs(cv[L] - L) for L in LEVELS])),
                      width=float(np.median(width[p])) if width[p] else float("nan"), n=len(cov[p][0.95]))
    groups = sorted({k[0] for k in cov_ds["tpred"]})

    def ce_of(p, gr):
        return np.mean([abs(np.mean(cov_ds[p][(gr, L)]) - L) for L in LEVELS])

    for p in out:
        if p != "tpred":
            gs = [gr for gr in groups if cov_ds[p].get((gr, 0.95))]
            marg = np.array([ce_of(p, gr) - ce_of("tpred", gr) for gr in gs])
            out[p].update(margin=float(marg.mean()), t=tstat(marg), pos=int((marg > 0).sum()), ngroups=len(marg))
    return out


def ece(p, o):
    p, o = np.asarray(p), np.asarray(o)
    b = np.clip(np.digitize(p, np.linspace(0, 1, 11)) - 1, 0, 9)
    return float(sum(abs(p[b == k].mean() - o[b == k].mean()) * (b == k).sum()
                     for k in range(10) if (b == k).sum()) / len(p))


# =============================================================================================
# Reporting
# =============================================================================================

RESULTS = []


def record(part, claim, value, target, tol, fmt="{:.1f}", target_text=None):
    ok = bool(abs(value - target) <= tol)
    RESULTS.append((part, claim, fmt.format(value), target_text or fmt.format(target), ok))
    return ok


def record_bool(part, claim, ok, value_text, target_text):
    RESULTS.append((part, claim, value_text, target_text, bool(ok)))
    return ok


def section(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def show(header, rows, indent=2):
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    fmt = lambda r: " " * indent + "  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r))
    print(fmt([str(h) for h in header]))
    print(" " * indent + "-" * (sum(w) + 2 * (len(w) - 1)))
    for r in rows:
        print(fmt(r))


# =============================================================================================
# Published tables (embedded at the end of the file)
# =============================================================================================

def parse_published(text):
    """`@ protocol dataset domains...` opens a table; each row is `method acc se acc se ...` (pp)."""
    tab, key = {}, None
    for line in text.strip().splitlines():
        tok = line.split()
        if tok[0] == "@":
            key = (tok[1], tok[2])
            tab[key] = {"doms": tok[3:], "algs": {}}
        else:
            v = np.array(tok[1:], float)
            tab[key]["algs"][tok[0]] = (v[0::2], v[1::2])
    return tab


def published_cells(tab):
    cells = []
    for (proto, ds), t in tab.items():
        for a, b in itertools.combinations(sorted(t["algs"]), 2):
            (xa, sa), (xb, sb) = t["algs"][a], t["algs"][b]
            cells.append(dict(g=xa - xb, var=sa ** 2 + sb ** 2, ds=ds, proto=proto))
    return cells


def versus_erm(tab):
    rows = []
    for (proto, ds), t in tab.items():
        erm, erm_se = t["algs"]["ERM"]
        for alg, (acc, se) in t["algs"].items():
            if alg == "ERM":
                continue
            g = acc - erm
            D = len(g)
            sem = math.sqrt((se ** 2 + erm_se ** 2).sum()) / D
            (lo, hi), pw = next_domain(g, 0.9)
            rows.append(dict(proto=proto, ds=ds, alg=alg, g=g, gain=g.mean(), z=g.mean() / sem, se=sem,
                             won=int((g > 0).sum()), D=D, pwin=float(pw), lo=lo, hi=hi, s=g.std(ddof=1)))
    return rows


# =============================================================================================
# Part 1
# =============================================================================================

def part1_method(tab):
    section("Part 1. Next-Domain Prediction (Algorithm 1) on one published comparison (Fig. 1)")
    t = tab[("domainbed", "OfficeHome")]
    (a, sa), (b, sb) = t["algs"]["CORAL"], t["algs"]["ERM"]
    g = a - b
    D = len(g)
    se = math.sqrt((sa ** 2 + sb ** 2).sum()) / D
    (lo, hi), pw = next_domain(g, 0.9)
    print("  Input: per-domain gains of CORAL over ERM, OfficeHome, current DomainBed release (pp)")
    print("    " + "  ".join(f"{d}: {x:+.1f}" for d, x in zip(t["doms"], g)))
    print(f"  Conventional reading : mean {g.mean():+.2f} pp, z = {g.mean() / se:.2f}, "
          f"95% interval [{g.mean() - Z95 * se:+.2f}, {g.mean() + Z95 * se:+.2f}] (precision of the benchmark mean)")
    print(f"  Next-Domain Pred.    : gain on an unseen domain in [{lo:+.2f}, {hi:+.2f}] pp with probability 0.90; "
          f"P(win) = {pw:.2f}")
    record("Fig. 1", "CORAL vs ERM, OfficeHome: mean gain (pp)", g.mean(), 2.13, 0.0051, "{:+.2f}")
    record("Fig. 1", "CORAL vs ERM, OfficeHome: z over seeds", g.mean() / se, 7.32, 0.0051, "{:.2f}")
    record("Fig. 1", "conventional 95% interval, lower (pp)", g.mean() - Z95 * se, 1.56, 0.0051, "{:+.2f}")
    record("Fig. 1", "conventional 95% interval, upper (pp)", g.mean() + Z95 * se, 2.69, 0.0051, "{:+.2f}")
    record("Fig. 1", "next-domain 90% range, lower (pp)", lo, -1.49, 0.0051, "{:+.2f}")
    record("Fig. 1", "next-domain 90% range, upper (pp)", hi, 5.74, 0.0051, "{:+.2f}")
    record("Fig. 1", "P(win) against ERM on a new domain", pw, 0.87, 0.0051, "{:.2f}")
    return g


# =============================================================================================
# Part 2. Theory (Sec. 4-5, Supp. A and I)
# =============================================================================================

TAB_MC = {  # Monte Carlo table of Supp. A: (D, S, rho) -> (seed formula, seed MC, Gaussian formula, Gaussian MC, t MC)
    (4, 3, 0.0): (61.9, 52.8, 82.2, 82.2, 94.9), (4, 3, 0.25): (49.2, 42.4, 82.2, 82.2, 95.0),
    (4, 3, 1.0): (33.9, 29.7, 82.2, 82.4, 95.0), (4, 10, 0.0): (61.9, 59.5, 82.2, 82.2, 95.1),
    (4, 10, 0.25): (36.1, 34.9, 82.2, 82.3, 95.1), (4, 10, 1.0): (20.8, 20.2, 82.2, 82.3, 95.0),
    (6, 3, 0.0): (54.1, 46.6, 87.1, 87.0, 95.0), (6, 3, 0.25): (42.5, 36.5, 87.1, 87.1, 95.0),
    (6, 3, 1.0): (28.9, 25.3, 87.1, 87.1, 95.1), (6, 10, 0.0): (54.1, 52.0, 87.1, 87.0, 95.0),
    (6, 10, 0.25): (30.8, 30.1, 87.1, 87.3, 95.1), (6, 10, 1.0): (17.7, 17.1, 87.1, 87.0, 95.1)}
TAB_SEEDCORR = {10.0: (95.0, 94.9, 94.8, 94.8), 1.0: (95.0, 94.3, 93.6, 92.7), 0.1: (95.0, 92.7, 89.0, 82.8)}


def seed_cov_formula(D, S, rho, z=Z95):
    """Proposition 1: coverage of mean +- z SE for the gain of a new domain (SE known)."""
    return 2 * stats.norm.cdf(z / math.sqrt((D + 1) * (1 + S * rho))) - 1


def gauss_cov_formula(D, level=0.95):
    """Proposition 2(a): coverage of mean +- z s for the gain of a new domain."""
    return 2 * stats.t.cdf(zq(level) / math.sqrt(1 + 1 / D), D - 1) - 1


def fresh_seed_formula(D, p, ratio, level=0.95, S=3):
    """Supp. I: coverage when the new domain comes from fresh runs (sigma = 1, tau^2 = ratio)."""
    E = ratio + (1 - p) / S
    V = (1 + 1 / D) * ratio + (1 + (1 + (D - 1) * p) / D) / S
    return 2 * stats.t.cdf(tq(level, D - 1) * math.sqrt((1 + 1 / D) * E / V), D - 1) - 1


def part2_theory(rng, example_gains):
    section("Part 2. Theory under Assumption 1, checked by Monte Carlo (Sec. 4-5, Supp. A, I)")

    # Theorem 1(i): exact coverage for every D, mu, tau, sigma, S
    R = 100_000
    configs = ((0.0, 0.0, 1.0, 1), (2.0, 1.0, 0.5, 3), (-1.0, 3.0, 2.0, 10))
    rows, worst = [], 0.0
    for D in (3, 4, 6, 10):
        for mu, tau, sig, S in configs:
            g = mu + tau * rng.standard_normal((R, D + 1, 1)) + sig * rng.standard_normal((R, D + 1, S))
            Y = g.mean(2)
            x, y = Y[:, :D], Y[:, D]
            dev, sc = np.abs(y - x.mean(1)), x.std(1, ddof=1) * math.sqrt(1 + 1 / D)
            cov = [float(np.mean(dev <= tq(L, D - 1) * sc)) for L in LEVELS]
            worst = max(worst, max(abs(c - L) / math.sqrt(L * (1 - L) / R) for c, L in zip(cov, LEVELS)))
            rows.append([D, f"({mu:g}, {tau:g}, {sig:g}, {S})"] + [f"{100 * c:.1f}" for c in cov])
    print("Theorem 1(i). Coverage (%) of the next-domain range; gains g_ds = mu + delta_d + eps_ds, "
          f"{R:,} replicates per row")
    show(["D", "(mu, tau, sigma, S)", "50", "80", "90", "95"], rows)
    record("Thm 1(i)", "coverage = nominal in all 48 cells (max dev., MC s.e.)", worst, 0.0, 4.5, "{:.2f}",
           target_text="< 4.5")

    # Theorem 1(ii)-(iii): the reference-prior posterior predictive and P(win) = E[pi | data]
    D = len(example_gains)
    xb, s = example_gains.mean(), example_gains.std(ddof=1)
    Rp = 2_000_000
    w2 = (D - 1) * s ** 2 / rng.chisquare(D - 1, Rp)
    mu = xb + np.sqrt(w2 / D) * rng.standard_normal(Rp)
    ynew = mu + np.sqrt(w2) * rng.standard_normal(Rp)
    (lo, hi), pw = next_domain(example_gains, 0.9)
    q = np.quantile(ynew, [0.05, 0.95])
    e_pi = float(np.mean(stats.norm.cdf(mu / np.sqrt(w2))))
    print(f"\nTheorem 1(ii)-(iii). Posterior under p(mu, omega) ~ 1/omega, sampled ({Rp:,} draws), CORAL vs ERM:")
    print(f"  90% posterior-predictive interval [{q[0]:+.2f}, {q[1]:+.2f}]   closed form [{lo:+.2f}, {hi:+.2f}]")
    print(f"  E[Phi(mu/omega) | data] = {e_pi:.4f}   P(Y_new > 0 | data) = {np.mean(ynew > 0):.4f}   "
          f"closed form F(Ybar / (s sqrt(1 + 1/D))) = {pw:.4f}")
    record("Thm 1(ii)", "posterior predictive = t range, lower end (pp)", q[0], lo, 0.05, "{:+.2f}")
    record("Thm 1(ii)", "posterior predictive = t range, upper end (pp)", q[1], hi, 0.05, "{:+.2f}")
    record("Thm 1(iii)", "E[pi | data] equals P(win) (tower rule)", e_pi, pw, 0.002, "{:.4f}")

    # Propositions 1 and 2(a), Monte Carlo table of Supp. A
    R = 100_000
    rows, dev = [], defaultdict(float)
    for (D, S, rho), ref in TAB_MC.items():
        g = math.sqrt(rho) * rng.standard_normal((R, D + 1, 1)) + rng.standard_normal((R, D + 1, S))
        Y = g.mean(2)
        x, y = Y[:, :D], Y[:, D]
        d_ = np.abs(y - x.mean(1))
        s_ = x.std(1, ddof=1)
        se_est = g[:, :D, :].mean(1).std(1, ddof=1) / math.sqrt(S)
        f_seed, f_gauss = 100 * seed_cov_formula(D, S, rho), 100 * gauss_cov_formula(D)
        mc_known = 100 * np.mean(d_ <= Z95 / math.sqrt(D * S))
        mc_est = 100 * np.mean(d_ <= Z95 * se_est)
        mc_gauss = 100 * np.mean(d_ <= Z95 * s_)
        mc_t = 100 * np.mean(d_ <= tq(0.95, D - 1) * s_ * math.sqrt(1 + 1 / D))
        dev["formula"] = max(dev["formula"], abs(f_seed - ref[0]), abs(f_gauss - ref[2]))
        dev["known"] = max(dev["known"], abs(mc_known - f_seed))
        dev["est"] = max(dev["est"], abs(mc_est - ref[1]))
        dev["gauss"] = max(dev["gauss"], abs(mc_gauss - f_gauss))
        dev["t"] = max(dev["t"], abs(mc_t - 95.0))
        rows.append([D, S, f"{rho:g}", f"{f_seed:.1f}", f"{mc_known:.1f}", f"{mc_est:.1f}", f"{ref[1]:.1f}",
                     f"{f_gauss:.1f}", f"{mc_gauss:.1f}", f"{mc_t:.1f}"])
    print("\nPropositions 1 and 2(a). Coverage (%) at nominal 95% of the gain of a new domain (Supp. A)")
    show(["D", "S", "rho", "seed: Prop.1", "MC (SE known)", "MC (SE est.)", "paper MC",
          "Gauss: Prop.2a", "MC", "Next-Domain MC"], rows)
    record("Prop 1/2a", "closed forms equal the table of Supp. A (max dev., pp)", dev["formula"], 0, 0.051, "{:.2f}",
           target_text="0")
    record("Prop 1", "closed form = MC with SE known (max dev., pp)", dev["known"], 0, 0.6, "{:.2f}",
           target_text="< 0.6")
    record("Prop 1", "MC with SE estimated vs paper MC (max dev., pp)", dev["est"], 0, 1.0, "{:.2f}",
           target_text="< 1.0")
    record("Prop 2a", "Gaussian MC = closed form (max dev., pp)", dev["gauss"], 0, 0.6, "{:.2f}",
           target_text="< 0.6")
    record("Thm 1(i)", "Next-Domain MC = 95% in every cell (max dev., pp)", dev["t"], 0, 0.6, "{:.2f}",
           target_text="< 0.6")

    seeds = (1, 3, 10, 30, 100, 1000)
    trend = [100 * seed_cov_formula(4, S, 0.25) for S in seeds]
    print("\n  Prop. 1, D = 4, rho = 0.25: coverage vs number of seeds S: "
          + ", ".join(f"S={S}: {c:.1f}%" for S, c in zip(seeds, trend)))
    record("Prop 1", "upper limit of the seed-level interval, D = 4 (%)", 100 * seed_cov_formula(4, 1, 0), 61.9, 0.051)
    record("Prop 1", "upper limit of the seed-level interval, D = 3 (%)", 100 * seed_cov_formula(3, 1, 0), 67.3, 0.051)
    record_bool("Prop 1", "coverage falls as seeds are added (tau > 0)", all(np.diff(trend) < 0),
                f"{trend[0]:.1f} -> {trend[-1]:.1f}", "decreasing")
    for D, ref in ((3, 76.8), (4, 82.2), (6, 87.1)):
        record("Prop 2a", f"Gaussian plug-in coverage at 95%, D = {D} (%)", 100 * gauss_cov_formula(D), ref, 0.051)

    # Proposition 2(b): conformal set from D = 4 domain gains
    x = rng.standard_normal(4)
    cands = (-1e6, -100.0, 0.0, 100.0, 1e6)
    in95 = [conformal_contains(x, y, 0.95) for y in cands]
    in75 = [conformal_contains(x, y, 0.75) for y in cands]
    print(f"\nProposition 2(b). Conformal set from D = 4 gains; candidates {cands}")
    print(f"  level 0.95: included {in95}  -> the whole real line")
    print(f"  level 0.75: included {in75}  -> finite (finite only for levels up to D/(D+1) = 0.80)")
    record_bool("Prop 2b", "conformal set at 95% from 4 domains is R", all(in95) and not in75[0] and not in75[-1],
                "R at 95%, finite at 75%", "R iff level > 80%")

    # Proposition 2(c): percentile bootstrap over D = 4 domains
    rb = np.random.default_rng(20261021)
    Rb, B, D = 4000, 1000, 4
    g = rb.standard_normal((Rb, D))
    new = rb.standard_normal(Rb)
    lo, hi = np.empty(Rb), np.empty(Rb)
    for c in range(0, Rb, 500):
        idx = rb.integers(0, D, size=(500, B, D))
        bm = np.take_along_axis(np.broadcast_to(g[c:c + 500, None, :], (500, B, D)), idx, 2).mean(2)
        lo[c:c + 500], hi[c:c + 500] = np.percentile(bm, [2.5, 97.5], axis=1)
    cm, cn = 100 * np.mean((lo <= 0) & (0 <= hi)), 100 * np.mean((lo <= new) & (new <= hi))
    print(f"\nProposition 2(c). Percentile bootstrap over 4 domains at 95%: covers mu {cm:.1f}%, "
          f"the next domain {cn:.1f}%")
    record("Prop 2c", "bootstrap covers the mean (%)", cm, 79.6, 2.0)
    record("Prop 2c", "bootstrap covers the next domain (%)", cn, 48.9, 2.0)

    # Corollary 1
    ratios = {D: tq(0.8, D - 1) * math.sqrt(1 + 1 / D) for D in (4, 6)}
    pis = [stats.norm.cdf(1 / math.sqrt(1 + 4 / S)) for S in (1, 3, 10, 100, 1000)]
    print(f"\nCorollary 1. P(win) >= 0.9 needs Ybar/s >= {ratios[4]:.2f} (D = 4), {ratios[6]:.2f} (D = 6). "
          f"Win-rate with mu = tau = 1, sigma = 2 as S grows: "
          + ", ".join(f"{p:.3f}" for p in pis) + f"; ceiling Phi(mu/tau) = {stats.norm.cdf(1):.3f}")
    record("Cor 1", "Ybar/s needed for P(win) >= 0.9, D = 4", ratios[4], 1.83, 0.0051, "{:.2f}")
    record("Cor 1", "Ybar/s needed for P(win) >= 0.9, D = 6", ratios[6], 1.59, 0.0051, "{:.2f}")
    record_bool("Cor 1", "seeds cannot lift the win-rate above Phi(mu/tau)",
                all(np.diff(pis) > 0) and pis[-1] < stats.norm.cdf(1), f"{pis[-1]:.3f}", f"< {stats.norm.cdf(1):.3f}")

    # Supp. I: correlated seed noise across domains
    R, S, D = 100_000, 3, 4
    rows, dshared, dfresh, dpaper = [], 0.0, 0.0, 0.0
    for ratio, ref in TAB_SEEDCORR.items():
        row = [f"{ratio:g}"]
        for p, pref in zip((0.0, 0.25, 0.5, 0.75), ref):
            res = {}
            for case in ("shared", "fresh"):
                Cm = (1 - p) * np.eye(D + 1) + p * np.ones((D + 1, D + 1))
                if case == "fresh":
                    Cm[D, :D] = Cm[:D, D] = 0.0
                eta = np.einsum("ij,rsj->rsi", np.linalg.cholesky(Cm), rng.standard_normal((R, S, D + 1)))
                Y = (math.sqrt(ratio) * rng.standard_normal((R, 1, D + 1)) + eta).mean(1)
                x, y = Y[:, :D], Y[:, D]
                res[case] = 100 * np.mean(np.abs(y - x.mean(1)) <= tq(0.95, D - 1) * x.std(1, ddof=1)
                                          * math.sqrt(1 + 1 / D))
            cf = 100 * fresh_seed_formula(D, p, ratio)
            dshared, dfresh = max(dshared, abs(res["shared"] - 95)), max(dfresh, abs(res["fresh"] - cf))
            dpaper = max(dpaper, abs(cf - pref))
            row.append(f"{res['shared']:.1f} / {res['fresh']:.1f} ({cf:.1f})")
        rows.append(row)
    print("\nSupp. I. Coverage (%) at 95% with shared-seed correlation p (D = 4, S = 3): "
          "shared seeds / fresh runs (closed form)")
    show(["tau^2/sigma^2", "p = 0", "p = 0.25", "p = 0.5", "p = 0.75"], rows)
    record("Supp I", "shared seeds: coverage stays at 95% (max dev., pp)", dshared, 0, 0.6, "{:.2f}",
           target_text="< 0.6")
    record("Supp I", "fresh runs: MC = closed form (max dev., pp)", dfresh, 0, 0.6, "{:.2f}", target_text="< 0.6")
    record("Supp I", "closed form = the table of Supp. I (max dev., pp)", dpaper, 0, 0.051, "{:.2f}", target_text="0")


# =============================================================================================
# Part 3. Published tables (Sec. 6.2-6.4, Sec. 7, Supp. B-D, F)
# =============================================================================================

PAPER_PUB = {  # Tables 2-3 and Supp. F, published rows
    "seed": dict(cov=(21.1, 38.5, 46.8, 53.4), ce=0.388, width=2.7, brier=0.205, t=9.06),
    "boot": dict(cov=(None, None, None, 42.8), ce=0.443, width=2.1, brier=0.214, t=142.31),
    "conf": dict(cov=(None, None, None, 100.0), ce=0.081, width=math.inf, t=5.89),
    "meta": dict(cov=(None, None, None, 99.9), ce=0.109, width=37.4, brier=0.177, t=4.89),
    "gauss": dict(cov=(38.6, 63.4, 72.7, 79.1), ce=0.153, width=5.4, brier=0.182, t=9.38),
    "tpred": dict(cov=(49.0, 79.6, 90.4, 95.9), ce=0.007, width=12.0, brier=0.177),
    "wins": dict(brier=0.181)}
PAPER_PWIN = {("domainbed", "CORAL"): 0.76, ("domainbed", "Fishr"): 0.71, ("domainbed", "SagNet"): 0.64,
              ("swad", "SWAD"): 0.85, ("swad", "Mixstyle"): 0.40, ("diwa_random", "MA"): 0.83,
              ("diwa_random", "ENS"): 0.86, ("diwa_random", "DiWA-uniform"): 0.81}


def part3_published(tab):
    section("Part 3. Published DG tables: held-out-domain test (Sec. 6.2-6.4) and applications (Sec. 7)")
    cells = published_cells(tab)
    n_pred = sum(len(c["g"]) for c in cells)
    n_rows = sum(len(t["algs"]) for t in tab.values())
    print(f"  {len(tab)} protocol-dataset tables, {n_rows} method rows, {len(cells)} within-protocol comparisons,"
          f" {n_pred} leave-one-domain-out predictions")
    record("Sec 6.1", "published comparisons", len(cells), 1000, 0, "{:.0f}")
    record("Sec 6.1", "held-out-domain predictions", n_pred, 4400, 0, "{:.0f}")

    cov, cov_ds, width, prob, outcome, gauss_pred = loo_test(cells)
    res = summarise(cov, cov_ds, width)
    brier = {p: float(np.mean((np.array(prob[p]) - outcome) ** 2)) for p in PROBS}
    rows = []
    for p in INTERVALS:
        r = res[p]
        test = "" if p == "tpred" else f"{r['pos']}/{r['ngroups']}  t = {r['t']:.2f}"
        wd = "inf" if math.isinf(r["width"]) else f"{r['width']:.1f}"
        rows.append([LABEL[p]] + [f"{100 * r['cov'][L]:.1f}" for L in LEVELS]
                    + [f"{r['ce']:.3f}", wd, f"{brier[p]:.3f}" if p in brier else "", test])
    rows.append([LABEL["wins"], "", "", "", "", "", "", f"{brier['wins']:.3f}", ""])
    print("\n  Coverage (%) of the held-out domain's gain, calibration error, median 95% width (pp), Brier of "
          "P(gain > 0),\n  and the dataset-level test (datasets where ours has lower CE, t of the margin)")
    show(["Method", "50", "80", "90", "95", "CE", "width", "Brier", "ours better"], rows)
    print(f"\n  Prop. 2(a) predicts the Gaussian's coverage at 95% without any fitted parameter: "
          f"{100 * gauss_pred:.1f}% (observed {100 * res['gauss']['cov'][0.95]:.1f}%)")
    print(f"  Expected calibration error of P(gain > 0), published tables: "
          + ", ".join(f"{LABEL[p]} {ece(prob[p], outcome):.3f}" for p in ("seed", "boot", "gauss", "wins", "meta", "tpred")))

    for p in ("tpred", "seed", "gauss", "boot", "meta", "conf"):
        record("Tab 2-3", f"coverage at 95%, {LABEL[p]} (%)", 100 * res[p]["cov"][0.95], PAPER_PUB[p]["cov"][3], 0.051)
    dmax = max(abs(100 * res[p]["cov"][L] - PAPER_PUB[p]["cov"][i])
               for p in ("tpred", "seed", "gauss") for i, L in enumerate(LEVELS))
    record("Tab 2", "all 12 coverages of Table 2, published (max dev., pp)", dmax, 0, 0.051, "{:.3f}", target_text="0")
    record("Tab 3", "calibration error, Next-Domain Prediction", res["tpred"]["ce"], 0.007, 0.0006, "{:.3f}")
    dmax = max(abs(res[p]["ce"] - PAPER_PUB[p]["ce"]) for p in INTERVALS)
    record("Tab 3", "calibration error, all six methods (max dev.)", dmax, 0, 0.0006, "{:.4f}", target_text="0")
    record("Tab 3", "median 95% width, Next-Domain Prediction (pp)", res["tpred"]["width"], 12.0, 0.051)
    record("Tab 3", "median 95% width, random-effects PI (pp)", res["meta"]["width"], 37.4, 0.051)
    dmax = max(abs(res[p]["width"] - PAPER_PUB[p]["width"]) for p in ("seed", "boot", "gauss"))
    record_bool("Tab 3", "widths: seed, bootstrap, Gaussian; conformal infinite",
                dmax <= 0.051 and math.isinf(res["conf"]["width"]), f"max dev. {dmax:.3f}", "0, inf")
    dmax = max(abs(brier[p] - PAPER_PUB[p]["brier"]) for p in PROBS if p != "conf")
    record("Tab 3", "Brier of P(gain > 0), six estimators (max dev.)", dmax, 0, 0.0006, "{:.4f}", target_text="0")
    dmax = max(abs(res[p]["t"] - PAPER_PUB[p]["t"]) for p in INTERVALS if p != "tpred")
    allpos = all(res[p]["pos"] == res[p]["ngroups"] == 5 for p in INTERVALS if p != "tpred")
    record_bool("Supp F", "ours better calibrated in 5/5 datasets vs every baseline", allpos,
                "5/5 for all" if allpos else "no", "5/5 for all")
    record("Supp F", "dataset-level t of the five margins (max dev.)", dmax, 0, 0.006, "{:.3f}", target_text="0")
    record("Sec 6.4", "Gaussian coverage predicted by Prop. 2(a) (%)", 100 * gauss_pred, 79.1, 0.051)

    # Sec. 7.1: every method against the ERM of its own protocol
    vs = versus_erm(tab)
    by = defaultdict(dict)
    for r in vs:
        by[(r["proto"], r["alg"])][r["ds"]] = r
    order = ("PACS", "VLCS", "OfficeHome", "TerraIncognita", "DomainNet")
    board = sorted(((k, np.mean([d[x]["pwin"] for x in order]), np.mean([d[x]["gain"] for x in order]))
                    for k, d in by.items() if len(d) == 5), key=lambda z: z[1])
    rows = [[k[1] + {"domainbed": "", "domainbed_v1": " (v1)", "swad": " (SWAD)", "diwa_random": " (DiWA)",
                     "diwa_lp": " (DiWA, LP)"}[k[0]], f"{gain:+.2f}"]
            + [f"{by[k][x]['pwin']:.2f}" for x in order] + [f"{pw:.2f}"]
            for k, pw, gain in board if k[0] in ("domainbed", "swad", "diwa_random")]
    print("\n  Sec. 7.1. P(win) against the ERM of the same protocol, per dataset and averaged")
    show(["Method", "gain", "PACS", "VLCS", "OH", "TI", "DN", "mean"], rows)
    db = [(k, pw) for k, pw, _ in board if k[0] == "domainbed"]
    best = max(db, key=lambda z: z[1])
    below = sum(pw < 0.5 for _, pw in db)
    print(f"  {below} of {len(db)} algorithms of the current DomainBed release have mean P(win) < 0.5; "
          f"the best is {best[0][1]} at {best[1]:.2f}")
    record("Sec 7.1", "DomainBed algorithms compared with ERM", len(db), 16, 0, "{:.0f}")
    record("Sec 7.1", "... with mean P(win) < 0.5 (more likely to lose)", below, 11, 0, "{:.0f}")
    record_bool("Sec 7.1", "best DomainBed algorithm by P(win)", best[0][1] == "CORAL" and abs(best[1] - 0.76) < 0.0051,
                f"{best[0][1]} {best[1]:.2f}", "CORAL 0.76")
    means = {k: pw for k, pw, _ in board}
    dmax = max(abs(means[k] - v) for k, v in PAPER_PWIN.items())
    record("Sec 7.1", "P(win) of SWAD, DiWA, ENS, MA, Fishr, ... (max dev.)", dmax, 0, 0.0051, "{:.4f}",
           target_text="0")

    sig = [r for r in vs if r["z"] > 1.96 and r["gain"] > 0]
    n_low, n90 = sum(r["pwin"] < 0.9 for r in sig), sum(r["pwin"] >= 0.9 for r in vs)
    print(f"\n  Of {len(vs)} comparisons with ERM, {len(sig)} are positive and significant at the seed level "
          f"(z > 1.96); {n_low} of those have P(win) < 0.9, and only {n90} comparisons reach P(win) >= 0.9")
    record("Sec 7.1", "algorithm-dataset comparisons with ERM", len(vs), 175, 0, "{:.0f}")
    record("Sec 7.1", "significant at the seed level (z > 1.96)", len(sig), 48, 0, "{:.0f}")
    record("Sec 7.1", "... of which P(win) < 0.9", n_low, 26, 0, "{:.0f}")
    record("Sec 7.1", "comparisons with P(win) >= 0.9", n90, 22, 0, "{:.0f}")
    sw = by[("swad", "SWAD")]["TerraIncognita"]
    print(f"  SWAD on TerraIncognita: wins {sw['won']}/{sw['D']} domains, gain {sw['gain']:+.2f} pp, z = {sw['z']:.2f}, "
          f"yet P(win) = {sw['pwin']:.2f} and the 90% next-domain range is [{sw['lo']:+.2f}, {sw['hi']:+.2f}] pp")
    dmax = max(abs(a - b) for a, b in ((sw["gain"], 2.18), (sw["z"], 3.00), (sw["pwin"], 0.87),
                                        (sw["lo"], -1.57), (sw["hi"], 5.92)))
    record("Sec 7.1", "SWAD/TerraIncognita example: 5 numbers (max dev.)", dmax, 0, 0.0051, "{:.4f}", target_text="0")

    # Sec. 7.4: planning benchmarks
    med_s = float(np.median([r["s"] for r in vs if r["proto"] == "domainbed"]))
    need = {D: tq(0.8, D - 1) * math.sqrt(1 + 1 / D) * med_s for D in (4, 6, 10, 20)}
    print(f"\n  Sec. 7.4. At the median spread s = {med_s:.2f} pp of DomainBed gains over ERM, P(win) >= 0.9 needs a mean "
          "gain of " + ", ".join(f"{v:.2f} pp at D = {D}" for D, v in need.items()))
    record("Sec 7.4", "median across-domain spread s (pp)", med_s, 1.52, 0.0051, "{:.2f}")
    record("Sec 7.4", "gain needed for P(win) >= 0.9 at D = 4 (pp)", need[4], 2.79, 0.0051, "{:.2f}")
    record("Sec 7.4", "gain needed for P(win) >= 0.9 at D = 20 (pp)", need[20], 2.07, 0.0051, "{:.2f}")


# =============================================================================================
# Part 4. Synthetic replica of the unseen-domain test (Sec. 6.5, Supp. E)
# =============================================================================================

SYNTHETIC = dict(
    channels=8, length=16, classes=5, template_amplitude=0.5, style_gain_sd=0.3, style_bias_sd=0.4,
    channel_mix_sd=0.12, max_shift=2, noise_range=[0.8, 1.3], spurious_sd=0.6, prior_concentration=4.0,
    n_train=600, n_eval=1000, pool=16, benchmarks=12, domains_per_benchmark=4, seeds=[0, 1, 2],
    methods=["erm", "coral", "dsu", "mixup", "groupdro"], steps=300, batch_per_domain=32, lr=3e-3,
    hidden=64, coral_lambda=1.0, dsu_p=0.5, mixup_alpha=0.2, groupdro_eta=0.01, design_seed=2027,
    primary="calibration error over levels 50/80/90/95, averaged over method pairs, one value per benchmark",
    rule="margins CE(gauss) - CE(tpred) and CE(seed) - CE(tpred); one-sample t across benchmarks; "
         "a margin is SUPPORTED iff its mean > 0 and t > 2")
_DATA = {}


@lru_cache(maxsize=None)
def class_templates(C, L, K, amplitude, seed):
    r = np.random.default_rng(seed)
    T = r.standard_normal((K, C, L))
    k = np.array([1, 2, 3, 2, 1.0]) / 9
    T = np.stack([[np.convolve(np.r_[t[-2:], t, t[:2]], k, "valid") for t in Tk] for Tk in T])
    T /= T.std(axis=(1, 2), keepdims=True)
    return amplitude * T, r.choice([-1.0, 1.0], size=(K, L))


def domain_sample(d, split, cfg):
    """Fixed sample of domain d. Domain parameters are i.i.d. draws, so the domains are exchangeable."""
    if (d, split) in _DATA:
        return _DATA[(d, split)]
    C, L, K = cfg["channels"], cfg["length"], cfg["classes"]
    T, codes = class_templates(C, L, K, cfg["template_amplitude"], cfg["design_seed"])
    r = np.random.default_rng([cfg["design_seed"], 1, d])
    gain = np.exp(r.normal(0, cfg["style_gain_sd"], C))            # style: per-channel gain and bias
    bias = r.normal(0, cfg["style_bias_sd"], C)
    mix = np.eye(C) + r.normal(0, cfg["channel_mix_sd"], (C, C))    # colour-like channel mixing
    shift = int(r.integers(-cfg["max_shift"], cfg["max_shift"] + 1))
    noise = r.uniform(*cfg["noise_range"])
    spurious = r.normal(0, cfg["spurious_sd"])                      # class cue whose sign varies by domain
    prior = r.dirichlet(cfg["prior_concentration"] * np.ones(K))
    n = cfg["n_train"] if split == "train" else cfg["n_eval"]
    rs = np.random.default_rng([cfg["design_seed"], 2 if split == "train" else 3, d])
    y = rs.choice(K, n, p=prior)
    x = gain[None, :, None] * np.roll(T[y], shift, -1) + bias[None, :, None]
    x = np.einsum("ij,njl->nil", mix, x) + noise * rs.standard_normal((n, C, L))
    x[:, -1] += spurious * codes[y]
    _DATA[(d, split)] = (torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.int64)))
    return _DATA[(d, split)]


def coral_penalty(a, b):
    ma, mb = a.mean(0, keepdim=True), b.mean(0, keepdim=True)
    ca = (a - ma).T @ (a - ma) / (len(a) - 1)
    cb = (b - mb).T @ (b - mb) / (len(b) - 1)
    return (ma - mb).pow(2).mean() + (ca - cb).pow(2).mean()


def dsu_perturb(x, rng, p):
    """DSU-style resampling of per-sample channel statistics (Li et al., ICLR 2022)."""
    if rng.random() > p:
        return x
    mu = x.mean(2, keepdim=True)
    sig = (x.var(2, keepdim=True) + 1e-6).sqrt()
    s_mu, s_sig = (mu.var(0, keepdim=True) + 1e-6).sqrt(), (sig.var(0, keepdim=True) + 1e-6).sqrt()
    eps = torch.from_numpy(rng.standard_normal((2,) + tuple(mu.shape)).astype(np.float32))
    return (x - mu) / sig * (sig + eps[1] * s_sig) + (mu + eps[0] * s_mu)


def dg_objective(method, body, head, xs, ys, q, rng, cfg):
    """Training objective of each DG method on one minibatch per source domain (DomainBed defaults)."""
    n = len(xs)
    if method in ("erm", "dsu"):
        x = torch.cat(xs)
        if method == "dsu":
            x = dsu_perturb(x, rng, cfg["dsu_p"])
        return F.cross_entropy(head(body(x)), torch.cat(ys)), q
    if method == "coral":
        f = [body(x) for x in xs]
        ce = sum(F.cross_entropy(head(fi), y) for fi, y in zip(f, ys)) / n
        pen = sum(coral_penalty(f[i], f[j]) for i, j in itertools.combinations(range(n), 2))
        return ce + cfg["coral_lambda"] * pen / (n * (n - 1) / 2), q
    if method == "groupdro":
        losses = torch.stack([F.cross_entropy(head(body(x)), y) for x, y in zip(xs, ys)])
        q = q * torch.exp(cfg["groupdro_eta"] * losses.detach())
        q = q / q.sum()
        return (q * losses).sum(), q
    if method == "mixup":
        perm, loss = rng.permutation(n), 0.0
        for k in range(n):
            i, j = perm[k], perm[(k + 1) % n]
            lam = float(rng.beta(cfg["mixup_alpha"], cfg["mixup_alpha"]))
            out = head(body(lam * xs[i] + (1 - lam) * xs[j]))
            loss = loss + lam * F.cross_entropy(out, ys[i]) + (1 - lam) * F.cross_entropy(out, ys[j])
        return loss / n, q
    raise ValueError(method)


def train_fold(sources, seed, cfg):
    """Trains every method on one source set and seed; returns its accuracy on every domain of the pool."""
    torch.set_num_threads(1)
    C, L, K, H = cfg["channels"], cfg["length"], cfg["classes"], cfg["hidden"]
    src = [domain_sample(d, "train", cfg) for d in sources]
    evals = [domain_sample(d, "eval", cfg) for d in range(cfg["pool"])]
    key = zlib.crc32(f"{seed}|{sources}".encode())
    batches = torch.from_numpy(np.random.default_rng(key).integers(
        0, cfg["n_train"], (cfg["steps"], len(sources), cfg["batch_per_domain"])))
    out = {}
    for method in cfg["methods"]:
        torch.manual_seed(key)                                     # paired: same init and batches per method
        body = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(C * L, H), torch.nn.ReLU(),
                                   torch.nn.Linear(H, H), torch.nn.ReLU())
        head = torch.nn.Linear(H, K)
        opt = torch.optim.Adam(list(body.parameters()) + list(head.parameters()), lr=cfg["lr"])
        rng = np.random.default_rng(key + 1)
        q = torch.full((len(sources),), 1.0 / len(sources))
        for step in range(cfg["steps"]):
            xs = [x[batches[step, i]] for i, (x, _) in enumerate(src)]
            ys = [y[batches[step, i]] for i, (_, y) in enumerate(src)]
            loss, q = dg_objective(method, body, head, xs, ys, q, rng, cfg)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out[method] = np.array([(head(body(x)).argmax(1) == y).float().mean().item() for x, y in evals])
    return sources, seed, out


def make_benchmarks(cfg):
    rng = np.random.default_rng(cfg["design_seed"])
    k = cfg["domains_per_benchmark"]
    benches = [tuple(range(k))]
    while len(benches) < cfg["benchmarks"]:
        b = tuple(sorted(rng.choice(cfg["pool"], k, replace=False).tolist()))
        if b not in benches:
            benches.append(b)
    return benches


def fold(bench, held):
    return tuple(d for d in bench if d != held)


def run_jobs(jobs, cfg, workers):
    acc, t0 = {}, time.time()
    step = max(1, len(jobs) // 10)

    def collect(result):
        sources, seed, out = result
        acc[(sources, seed)] = out
        if len(acc) % step == 0 or len(acc) == len(jobs):
            print(f"  trained {len(acc):4d}/{len(jobs)} fold models x {len(cfg['methods'])} methods "
                  f"({time.time() - t0:.0f} s)", flush=True)

    if workers <= 1:
        for s, sd in jobs:
            collect(train_fold(s, sd, cfg))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for f in as_completed([ex.submit(train_fold, s, sd, cfg) for s, sd in jobs]):
                collect(f.result())
    return acc


def part4_synthetic(args):
    section("Part 4. Synthetic replica of the pre-registered unseen-domain test (Sec. 6.5, Supp. E)")
    if torch is None:
        print("  torch is not installed: Part 4 skipped (install the CPU build of PyTorch to run it).")
        return None
    cfg = dict(SYNTHETIC)
    if args.quick:
        cfg.update(benchmarks=4, steps=150)
    design = json.dumps(cfg, sort_keys=True)
    digest = hashlib.sha256(design.encode()).hexdigest()
    benches = make_benchmarks(cfg)
    S, pool = len(cfg["seeds"]), cfg["pool"]
    pairs = list(itertools.combinations(cfg["methods"], 2))
    jobs = sorted({(fold(b, h), s) for b in benches for h in b for s in cfg["seeds"]})
    print(f"  Design fixed before training, sha256 {digest[:16]}...{' (--quick: smoke test only)' if args.quick else ''}")
    print(f"  Primary statistic: {cfg['primary']}.\n  Decision rule: {cfg['rule']}.")
    print(f"  Pool of {pool} exchangeable domains; {len(benches)} four-domain benchmarks, each scored on its "
          f"{pool - cfg['domains_per_benchmark']} external domains;\n  methods {', '.join(cfg['methods'])} "
          f"({len(pairs)} pairs); seeds {cfg['seeds']}; {len(jobs)} fold models x {len(cfg['methods'])} methods "
          f"= {len(jobs) * len(cfg['methods'])} training runs on {args.workers} worker(s)")
    t0 = time.time()
    acc = run_jobs(jobs, cfg, args.workers)
    train_min = (time.time() - t0) / 60

    per_bench, loo_cells, sig_rows = [], [], []
    widths = {p: [] for p in INTERVALS}
    pw_err, brier = {p: [] for p in PROBS}, {p: [] for p in PROBS}
    var_parts, held_acc, ext_acc = [], defaultdict(list), defaultdict(list)
    for bi, b in enumerate(benches):
        ext = [j for j in range(pool) if j not in b]
        for mth in cfg["methods"]:
            for h in b:
                for s in cfg["seeds"]:
                    held_acc[mth].append(acc[(fold(b, h), s)][mth][h])
                    ext_acc[mth].append(acc[(fold(b, h), s)][mth][ext].mean())
        cov = {p: {L: [] for L in LEVELS} for p in INTERVALS}
        for A, B in pairs:
            G = np.stack([np.stack([100 * (acc[(fold(b, h), s)][A] - acc[(fold(b, h), s)][B])
                                    for s in cfg["seeds"]]) for h in b])            # (D, S, pool), pp
            perseed = np.stack([G[i, :, h] for i, h in enumerate(b)])            # held-out gains (D, S)
            Y = perseed.mean(1)
            targets = G[:, :, ext].mean(1).ravel()                               # gains on new domains
            se = perseed.mean(0).std(ddof=1) / math.sqrt(S)
            iv, pr, w95 = predict_all(Y, perseed.var(1, ddof=1) / S, se)
            for p in INTERVALS:
                for L in LEVELS:
                    cov[p][L].append(np.mean([contains(iv[L][p], t, L) for t in targets]))
                if p in w95:
                    widths[p].append(w95[p])
            won = (targets > 0).astype(float)
            for p in PROBS:
                if pr[p] is not None:
                    pw_err[p].append(abs(pr[p] - won.mean()))
                    brier[p].append(np.mean((pr[p] - won) ** 2))
            if se > 0 and Y.mean() / se > 1.96:
                sig_rows.append((pr["seed"], pr["tpred"], won.mean()))
            loo_cells.append(dict(g=Y, perseed=perseed, ds=bi))
            var_parts.append((Y.var(ddof=1), perseed.var(1, ddof=1).mean()))
        per_bench.append({p: {L: float(np.mean(cov[p][L])) for L in LEVELS} for p in INTERVALS})
    ce = [{p: float(np.mean([abs(cb[p][L] - L) for L in LEVELS])) for p in INTERVALS} for cb in per_bench]
    print(f"  training finished in {train_min:.1f} min")

    print("\n  Mean accuracy (%) of the fold models, for context: held-out benchmark domain / external domains")
    print("    " + "   ".join(f"{m}: {100 * np.mean(held_acc[m]):.1f} / {100 * np.mean(ext_acc[m]):.1f}"
                              for m in cfg["methods"]))

    rows = []
    for p in INTERVALS:
        cv = [100 * np.mean([cb[p][L] for cb in per_bench]) for L in LEVELS]
        marg = np.array([c[p] - c["tpred"] for c in ce])
        test = "" if p == "tpred" else f"{(marg > 0).sum()}/{len(marg)}  t = {tstat(marg):.2f}"
        w = np.median(widths[p])
        rows.append([LABEL[p]] + [f"{c:.1f}" for c in cv]
                    + [f"{np.mean([c[p] for c in ce]):.3f}", "inf" if math.isinf(w) else f"{w:.1f}",
                       f"{np.mean(brier[p]):.3f}" if brier.get(p) else "",
                       f"{np.mean(pw_err[p]):.3f}" if pw_err.get(p) else "", test])
    rows.append([LABEL["wins"], "", "", "", "", "", "", f"{np.mean(brier['wins']):.3f}",
                 f"{np.mean(pw_err['wins']):.3f}", ""])
    print(f"\n  Coverage (%) of the gains on domains outside each benchmark (mean over {len(benches)} benchmarks), "
          "CE, median 95% width (pp),\n  Brier of P(gain > 0), |P(win) - realised win share|, and the "
          "benchmark-level test (benchmarks where ours has lower CE, t)")
    show(["Method", "50", "80", "90", "95", "CE", "width", "Brier", "|P-win|", "ours better"], rows)

    loo = summarise(*loo_test(loo_cells)[:3])
    ext95 = 100 * np.mean([cb["tpred"][0.95] for cb in per_bench])
    tau2 = np.mean([max(0.0, vy - vs / S) for vy, vs in var_parts])
    sig2 = np.mean([vs for _, vs in var_parts])
    seed95 = 100 * np.mean([cb["seed"][0.95] for cb in per_bench])
    print(f"\n  Leave-one-out inside the benchmarks (the test of Sec. 6.2): Next-Domain Prediction covers "
          f"{100 * loo['tpred']['cov'][0.95]:.1f}% at 95%; on new domains {ext95:.1f}%")
    print(f"  Between-domain / run-to-run variance of the gains: rho = {tau2 / sig2:.2f}. Seed-level coverage "
          f"{seed95:.1f}%, below the {100 * seed_cov_formula(4, 1, 0):.1f}% limit of Prop. 1 at D = 4")
    if sig_rows:
        a = np.array(sig_rows)
        print(f"  {len(a)} comparisons are significant at the seed level (z > 1.96). Mean seed-level P(gain > 0) "
              f"{a[:, 0].mean():.2f}, mean P(win) {a[:, 1].mean():.2f}, realised win share on new domains "
              f"{a[:, 2].mean():.2f}")

    verdict = {}
    for base in ("gauss", "seed"):
        marg = np.array([c[base] - c["tpred"] for c in ce])
        m, t = float(marg.mean()), tstat(marg)
        verdict[base] = (m, t, int((marg > 0).sum()), len(marg), "SUPPORTED" if m > 0 and t > 2 else "NOT SUPPORTED")
    print("\n  PRIMARY (fixed before training):")
    for base, (m, t, pos, n, v) in verdict.items():
        print(f"    CE({base}) - CE(next-domain) = {m:+.3f}, t = {t:.2f}, positive in {pos}/{n} benchmarks: {v}")
    if args.quick:
        print("    (--quick: fewer benchmarks and steps; the full run is the test)")
    return dict(verdict=verdict, quick=args.quick, ext95=ext95, seed95=seed95,
                gauss95=100 * np.mean([cb["gauss"][0.95] for cb in per_bench]), minutes=train_min)


# =============================================================================================
# Summary
# =============================================================================================

def summary(synthetic, elapsed):
    section("Summary: the paper's claims, recomputed")
    show(["Part", "Claim", "POC", "Paper", ""],
         [[p, c, v, t, "OK" if ok else "BAD"] for p, c, v, t, ok in RESULTS])
    n_ok = sum(r[4] for r in RESULTS)
    print(f"\n  {n_ok} of {len(RESULTS)} checks agree with the paper or with the closed form.")
    if synthetic:
        print(f"  Synthetic unseen-domain test{' (--quick)' if synthetic['quick'] else ''}: coverage at 95% "
              f"Next-Domain {synthetic['ext95']:.1f}%, Gaussian {synthetic['gauss95']:.1f}%, "
              f"seed SE {synthetic['seed95']:.1f}%; primary margins: "
              + "; ".join(f"vs {b} {v[4]} (t = {v[1]:.2f})" for b, v in synthetic["verdict"].items()))
    print(f"  Total time {elapsed / 60:.1f} min.")
    return n_ok == len(RESULTS)


def main():
    ap = argparse.ArgumentParser(description="Next-Domain Prediction: proof of concept (CPU).")
    ap.add_argument("--quick", action="store_true", help="smaller synthetic study, as a smoke test")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                    help="processes for the synthetic study (default: min(4, CPUs))")
    ap.add_argument("--skip-training", action="store_true", help="run Parts 1-3 only")
    args = ap.parse_args()
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True)
    tab = parse_published(PUBLISHED)
    example = part1_method(tab)
    part2_theory(np.random.default_rng(2027), example)
    part3_published(tab)
    synthetic = None if args.skip_training else part4_synthetic(args)
    sys.exit(0 if summary(synthetic, time.time() - t0) else 1)


# =============================================================================================
# Published per-domain test accuracies (%) and their standard errors over three trials, as printed
# in DomainBed v1 (arXiv:2007.01434v1, App. B), the current DomainBed release as tabulated by Fishr
# (arXiv:2109.02934, App. D.4), SWAD (arXiv:2102.08604, Tables 9-13, its own protocol) and DiWA
# (arXiv:2205.09739, Tables 8-12, "our runs"). Training-domain validation; rows without SEs omitted.
# =============================================================================================

PUBLISHED = """
@ domainbed_v1 VLCS C L S V
ERM       97.6  1.0   63.3  0.9   72.2  0.5   76.4  1.5
IRM       97.6  0.3   65.0  0.9   72.9  0.5   76.9  1.3
GroupDRO  97.7  0.4   62.5  1.1   70.1  0.7   78.4  0.9
Mixup     97.9  0.3   64.5  0.6   71.5  0.9   76.9  1.3
MLDG      98.1  0.3   63.0  0.9   73.5  0.6   73.7  0.3
CORAL     98.8  0.1   64.6  0.8   71.7  1.4   75.8  0.4
MMD       97.1  0.4   63.4  0.7   71.4  0.8   74.9  2.5
DANN      98.5  0.2   64.9  1.1   73.1  0.7   78.3  0.3
CDANN     97.5  0.1   65.2  0.4   73.4  1.1   76.9  0.2
@ domainbed_v1 PACS A C P S
ERM       88.1  0.1   77.9  1.3   97.8  0.0   79.1  0.9
IRM       85.0  1.6   77.6  0.9   96.7  0.3   78.5  2.6
GroupDRO  86.4  0.3   79.9  0.8   98.0  0.3   72.1  0.7
Mixup     86.5  0.4   76.6  1.5   97.7  0.2   76.5  1.2
MLDG      89.1  0.9   78.8  0.7   97.0  0.9   74.4  2.0
CORAL     87.7  0.6   79.2  1.1   97.6  0.0   79.4  0.7
MMD       84.5  0.6   79.7  0.7   97.5  0.4   78.1  1.3
DANN      85.9  0.5   79.9  1.4   97.6  0.2   75.2  2.8
CDANN     84.0  0.9   78.5  1.5   97.0  0.4   71.8  3.9
@ domainbed_v1 OfficeHome A C P R
ERM       62.7  1.1   53.4  0.6   76.5  0.4   77.3  0.3
IRM       61.8  1.0   52.3  1.0   75.2  0.8   77.2  1.1
GroupDRO  61.6  0.7   52.9  0.2   75.5  0.5   77.7  0.2
Mixup     64.7  0.7   54.7  0.6   77.3  0.3   79.2  0.3
MLDG      63.7  0.3   54.5  0.6   75.9  0.4   78.6  0.1
CORAL     64.4  0.3   55.3  0.5   76.7  0.5   77.9  0.5
MMD       63.0  0.1   53.7  0.9   76.1  0.3   78.1  0.5
DANN      59.3  1.1   51.7  0.2   74.1  0.8   76.6  0.6
CDANN     61.0  1.4   51.1  0.7   74.1  0.3   76.0  0.7
@ domainbed_v1 TerraIncognita L100 L38 L43 L46
ERM       50.8  1.8   42.5  0.7   57.9  0.6   37.6  1.2
IRM       52.2  3.1   43.4  2.4   57.7  1.5   38.1  0.7
GroupDRO  47.2  1.6   40.1  1.6   57.6  0.9   43.0  0.7
Mixup     60.6  1.3   41.1  1.8   58.5  0.8   35.2  1.1
MLDG      48.5  3.3   42.8  0.4   56.8  0.9   36.3  0.5
CORAL     48.6  0.9   42.2  3.5   55.9  0.6   38.7  0.7
MMD       52.2  5.8   47.0  0.6   57.8  1.3   40.3  0.5
DANN      49.0  3.8   46.3  1.7   57.6  0.8   40.6  1.7
CDANN     49.5  3.8   44.8  1.0   57.3  1.1   38.8  1.7
@ domainbed_v1 DomainNet clip info paint quick real sketch
ERM       58.4  0.3   19.2  0.4   46.3  0.5   12.8  0.0   60.6  0.5   49.7  0.8
IRM       51.0  3.3   16.8  1.0   38.8  2.1   11.8  0.5   51.5  3.6   44.2  3.1
GroupDRO  47.8  0.6   17.1  0.6   36.6  0.7    8.8  0.4   51.5  0.6   40.7  0.3
Mixup     55.3  0.3   18.2  0.3   45.0  1.0   12.5  0.3   57.1  1.2   49.2  0.3
MLDG      59.5  0.0   19.8  0.4   48.3  0.5   13.0  0.4   59.5  1.0   50.4  0.7
CORAL     58.7  0.2   20.9  0.3   47.3  0.3   13.6  0.3   60.2  0.3   50.2  0.6
MMD       54.6  1.7   19.3  0.3   44.9  1.1   11.4  0.5   59.5  0.2   47.0  1.6
DANN      53.8  0.7   17.8  0.3   43.5  0.3   11.9  0.5   56.4  0.3   46.7  0.5
CDANN     53.4  0.4   18.3  0.7   44.8  0.3   12.9  0.2   57.5  0.4   46.7  0.2
@ domainbed VLCS C L S V
ERM        97.7  0.4   64.3  0.9   73.4  0.5   74.6  1.3
IRM        98.6  0.1   64.9  0.9   73.4  0.6   77.3  0.9
GroupDRO   97.3  0.3   63.4  0.9   69.5  0.8   76.7  0.7
Mixup      98.3  0.6   64.8  1.0   72.1  0.5   74.3  0.8
MLDG       97.4  0.2   65.2  0.7   71.0  1.4   75.3  1.0
CORAL      98.3  0.1   66.1  1.2   73.4  0.3   77.5  1.2
MMD        97.7  0.1   64.0  1.1   72.8  0.2   75.3  3.3
DANN       99.0  0.3   65.1  1.4   73.1  0.3   77.2  0.6
CDANN      97.1  0.3   65.1  1.2   70.7  0.8   77.1  1.5
MTL        97.8  0.4   64.3  0.3   71.5  0.7   75.3  1.7
SagNet     97.9  0.4   64.5  0.5   71.4  1.3   77.5  0.5
ARM        98.7  0.2   63.6  0.7   71.3  1.2   76.7  0.6
VREx       98.4  0.3   64.4  1.4   74.1  0.4   76.2  1.3
RSC        97.9  0.1   62.5  0.7   72.3  1.2   75.6  0.8
AND-mask   97.8  0.4   64.3  1.2   73.5  0.7   76.8  2.6
SAND-mask  98.5  0.3   63.6  0.9   70.4  0.8   77.1  0.8
Fishr      98.9  0.3   64.0  0.5   71.5  0.2   76.8  0.7
@ domainbed PACS A C P S
ERM        84.7  0.4   80.8  0.6   97.2  0.3   79.3  1.0
IRM        84.8  1.3   76.4  1.1   96.7  0.6   76.1  1.0
GroupDRO   83.5  0.9   79.1  0.6   96.7  0.3   78.3  2.0
Mixup      86.1  0.5   78.9  0.8   97.6  0.1   75.8  1.8
MLDG       85.5  1.4   80.1  1.7   97.4  0.3   76.6  1.1
CORAL      88.3  0.2   80.0  0.5   97.5  0.3   78.8  1.3
MMD        86.1  1.4   79.4  0.9   96.6  0.2   76.5  0.5
DANN       86.4  0.8   77.4  0.8   97.3  0.4   73.5  2.3
CDANN      84.6  1.8   75.5  0.9   96.8  0.3   73.5  0.6
MTL        87.5  0.8   77.1  0.5   96.4  0.8   77.3  1.8
SagNet     87.4  1.0   80.7  0.6   97.1  0.1   80.0  0.4
ARM        86.8  0.6   76.8  0.5   97.4  0.3   79.3  1.2
VREx       86.0  1.6   79.1  0.6   96.9  0.5   77.7  1.7
RSC        85.4  0.8   79.7  1.8   97.6  0.3   78.2  1.2
AND-mask   85.3  1.4   79.2  2.0   96.9  0.4   76.2  1.4
SAND-mask  85.8  1.7   79.2  0.8   96.3  0.2   76.9  2.0
Fishr      88.4  0.2   78.7  0.7   97.0  0.1   77.8  2.0
@ domainbed OfficeHome A C P R
ERM        61.3  0.7   52.4  0.3   75.8  0.1   76.6  0.3
IRM        58.9  2.3   52.2  1.6   72.1  2.9   74.0  2.5
GroupDRO   60.4  0.7   52.7  1.0   75.0  0.7   76.0  0.7
Mixup      62.4  0.8   54.8  0.6   76.9  0.3   78.3  0.2
MLDG       61.5  0.9   53.2  0.6   75.0  1.2   77.5  0.4
CORAL      65.3  0.4   54.4  0.5   76.5  0.1   78.4  0.5
MMD        60.4  0.2   53.3  0.3   74.3  0.1   77.4  0.6
DANN       59.9  1.3   53.0  0.3   73.6  0.7   76.9  0.5
CDANN      61.5  1.4   50.4  2.4   74.4  0.9   76.6  0.8
MTL        61.5  0.7   52.4  0.6   74.9  0.4   76.8  0.4
SagNet     63.4  0.2   54.8  0.4   75.8  0.4   78.3  0.3
ARM        58.9  0.8   51.0  0.5   74.1  0.1   75.2  0.3
VREx       60.7  0.9   53.0  0.9   75.3  0.1   76.6  0.5
RSC        60.7  1.4   51.4  0.3   74.8  1.1   75.1  1.3
AND-mask   59.5  1.2   51.7  0.2   73.9  0.4   77.1  0.2
SAND-mask  60.3  0.5   53.3  0.7   73.5  0.7   76.2  0.3
Fishr      62.4  0.5   54.4  0.4   76.2  0.5   78.3  0.1
@ domainbed TerraIncognita L100 L38 L43 L46
ERM        49.8  4.4   42.1  1.4   56.9  1.8   35.7  3.9
IRM        54.6  1.3   39.8  1.9   56.2  1.8   39.6  0.8
GroupDRO   41.2  0.7   38.6  2.1   56.7  0.9   36.4  2.1
Mixup      59.6  2.0   42.2  1.4   55.9  0.8   33.9  1.4
MLDG       54.2  3.0   44.3  1.1   55.6  0.3   36.9  2.2
CORAL      51.6  2.4   42.2  1.0   57.0  1.0   39.8  2.9
MMD        41.9  3.0   34.8  1.0   57.0  1.9   35.2  1.8
DANN       51.1  3.5   40.6  0.6   57.4  0.5   37.7  1.8
CDANN      47.0  1.9   41.3  4.8   54.9  1.7   39.8  2.3
MTL        49.3  1.2   39.6  6.3   55.6  1.1   37.8  0.8
SagNet     53.0  2.9   43.0  2.5   57.9  0.6   40.4  1.3
ARM        49.3  0.7   38.3  2.4   55.8  0.8   38.7  1.3
VREx       48.2  4.3   41.7  1.3   56.8  0.8   38.7  3.1
RSC        50.2  2.2   39.2  1.4   56.3  1.4   40.8  0.6
AND-mask   50.0  2.9   40.2  0.8   53.3  0.7   34.8  1.9
SAND-mask  45.7  2.9   31.6  4.7   55.1  1.0   39.0  1.8
Fishr      50.2  3.9   43.9  0.8   55.7  2.2   39.8  1.0
@ domainbed DomainNet clip info paint quick real sketch
ERM        58.1  0.3   18.8  0.3   46.7  0.3   12.2  0.4   59.6  0.1   49.8  0.4
IRM        48.5  2.8   15.0  1.5   38.3  4.3   10.9  0.5   48.2  5.2   42.3  3.1
GroupDRO   47.2  0.5   17.5  0.4   33.8  0.5    9.3  0.3   51.6  0.4   40.1  0.6
Mixup      55.7  0.3   18.5  0.5   44.3  0.5   12.5  0.4   55.8  0.3   48.2  0.5
MLDG       59.1  0.2   19.1  0.3   45.8  0.7   13.4  0.3   59.6  0.2   50.2  0.4
CORAL      59.2  0.1   19.7  0.2   46.6  0.3   13.4  0.4   59.8  0.2   50.1  0.6
MMD        32.1 13.3   11.0  4.6   26.8 11.3    8.7  2.1   32.7 13.8   28.9 11.9
DANN       53.1  0.2   18.3  0.1   44.2  0.7   11.8  0.1   55.5  0.4   46.8  0.6
CDANN      54.6  0.4   17.3  0.1   43.7  0.9   12.1  0.7   56.2  0.4   45.9  0.5
MTL        57.9  0.5   18.5  0.4   46.0  0.1   12.5  0.1   59.5  0.3   49.2  0.1
SagNet     57.7  0.3   19.0  0.2   45.3  0.3   12.7  0.5   58.1  0.5   48.8  0.2
ARM        49.7  0.3   16.3  0.5   40.9  1.1    9.4  0.1   53.4  0.4   43.5  0.4
VREx       47.3  3.5   16.0  1.5   35.8  4.6   10.9  0.3   49.6  4.9   42.0  3.0
RSC        55.0  1.2   18.3  0.5   44.4  0.6   12.2  0.2   55.7  0.7   47.8  0.9
AND-mask   52.3  0.8   16.6  0.3   41.6  1.1   11.3  0.1   55.8  0.4   45.4  0.9
SAND-mask  43.8  1.3   14.8  0.3   38.2  0.6    9.0  0.3   47.0  1.1   39.9  0.6
Fishr      58.2  0.5   20.2  0.2   47.7  0.3   12.7  0.2   60.3  0.2   50.8  0.1
@ swad PACS A C P S
ERM       85.7  0.6   77.1  0.8   97.4  0.4   76.6  0.7
Mixstyle  86.8  0.5   79.0  1.4   96.6  0.1   78.5  2.3
SWAD      89.3  0.2   83.4  0.6   97.3  0.3   82.5  0.5
@ swad VLCS C L S V
ERM       98.0  0.3   64.7  1.2   71.4  1.2   75.2  1.6
Mixstyle  98.6  0.3   64.5  1.1   72.6  0.5   75.7  1.7
SWAD      98.8  0.1   63.3  0.3   75.3  0.5   79.2  0.6
@ swad OfficeHome A C P R
Mixstyle  51.1  0.3   53.2  0.4   68.2  0.7   69.2  0.6
ERM       63.1  0.3   51.9  0.4   77.2  0.5   78.1  0.2
SWAD      66.1  0.4   57.7  0.4   78.4  0.1   80.2  0.2
@ swad TerraIncognita L100 L38 L43 L46
Mixstyle  54.3  1.1   34.1  1.1   55.9  1.1   31.7  2.1
ERM       54.3  0.4   42.5  0.7   55.6  0.3   38.8  2.5
SWAD      55.4  0.0   44.9  1.1   59.7  0.4   39.9  0.2
@ swad DomainNet clip info paint quick real sketch
Mixstyle  51.9  0.4   13.3  0.2   37.0  0.5   12.3  0.1   46.1  0.3   43.4  0.4
ERM       63.0  0.2   21.2  0.2   50.1  0.4   13.9  0.5   63.7  0.2   52.0  0.5
SWAD      66.0  0.1   22.4  0.3   53.5  0.1   16.1  0.2   65.8  0.4   55.5  0.3
@ diwa_random PACS A C P S
ERM              87.6  0.4   80.1  1.5   97.7  0.3   76.7  1.2
MA               89.9  0.1   83.3  0.4   97.8  0.2   80.6  0.3
ENS              88.9  0.4   82.3  0.5   97.4  0.3   83.2  0.3
DiWA-restricted  90.0  0.3   82.0  0.5   97.5  0.1   82.0  0.6
DiWA-uniform     90.1  0.6   83.3  0.6   98.2  0.1   83.4  0.4
@ diwa_lp PACS A C P S
ERM              86.8  0.8   80.6  1.0   97.4  0.4   78.7  2.0
MA               89.5  0.1   82.8  0.2   97.8  0.1   80.9  1.3
ENS              89.6  0.2   81.6  0.3   97.8  0.2   83.5  0.5
DiWA-restricted  89.3  0.2   82.8  0.2   98.0  0.1   82.0  0.9
DiWA-uniform-M5  89.9  0.5   82.3  0.3   97.7  0.4   81.7  0.8
DiWA-uniform     90.1  0.2   82.8  0.6   98.3  0.1   83.3  0.4
@ diwa_random VLCS C L S V
ERM              97.9  0.5   64.2  0.3   73.5  0.5   74.9  1.2
MA               98.5  0.2   63.5  0.2   74.4  0.8   77.3  0.3
ENS              98.6  0.1   64.9  0.2   73.5  0.3   77.7  0.3
DiWA-restricted  98.3  0.1   63.9  0.2   75.6  0.2   79.1  0.3
DiWA-uniform     98.4  0.1   63.4  0.1   75.5  0.3   78.9  0.6
@ diwa_lp VLCS C L S V
ERM              98.1  0.3   64.4  0.3   72.5  0.5   77.7  1.3
MA               98.9  0.0   62.9  0.5   73.7  0.3   78.7  0.6
ENS              98.5  0.1   64.9  0.1   73.4  0.4   77.2  0.4
DiWA-restricted  98.4  0.0   64.1  0.2   73.3  0.4   78.1  0.8
DiWA-uniform-M5  98.8  0.0   63.8  0.5   72.9  0.2   77.6  0.5
DiWA-uniform     98.8  0.1   62.8  0.2   73.9  0.3   78.3  0.1
@ diwa_random OfficeHome A C P R
ERM              62.9  1.3   54.0  0.2   75.7  0.9   77.0  0.8
MA               65.0  0.2   57.9  0.3   78.5  0.1   79.7  0.1
ENS              66.1  0.1   57.0  0.3   79.0  0.2   80.0  0.1
DiWA-restricted  66.7  0.1   57.0  0.3   78.5  0.3   79.9  0.3
DiWA-uniform     67.3  0.2   57.9  0.2   79.0  0.2   79.9  0.1
@ diwa_lp OfficeHome A C P R
ERM              63.9  1.2   54.8  0.6   78.7  0.1   80.4  0.2
MA               67.4  0.4   57.3  0.9   79.7  0.1   81.7  0.6
ENS              67.0  0.1   57.9  0.4   80.0  0.2   81.7  0.3
DiWA-restricted  67.8  0.5   57.2  0.5   79.6  0.1   81.4  0.4
DiWA-uniform-M5  68.4  0.4   57.4  0.5   79.2  0.2   80.9  0.4
DiWA-uniform     68.4  0.2   58.2  0.5   80.0  0.1   81.7  0.3
@ diwa_random TerraIncognita L100 L38 L43 L46
ERM              56.3  2.9   43.1  1.6   57.1  1.0   36.7  0.7
MA               53.2  0.4   46.3  1.0   60.1  0.6   40.2  0.8
ENS              56.4  1.5   45.3  0.4   61.0  0.3   41.4  0.5
DiWA-restricted  55.6  1.5   47.5  0.5   59.5  0.5   39.4  0.2
DiWA-uniform     52.2  1.8   46.2  0.4   59.2  0.2   37.8  0.6
@ diwa_lp TerraIncognita L100 L38 L43 L46
ERM              59.9  4.2   46.9  0.9   54.6  0.3   40.1  2.2
MA               54.6  1.4   48.6  0.4   59.9  0.7   42.7  0.8
ENS              55.6  1.4   45.4  0.4   61.0  0.4   41.3  0.3
DiWA-restricted  58.5  2.2   48.2  0.3   58.5  0.3   41.1  1.2
DiWA-uniform-M5  56.0  2.5   48.9  0.8   58.4  0.2   40.6  0.8
DiWA-uniform     56.3  1.9   49.4  0.7   59.9  0.4   39.8  0.5
@ diwa_random DomainNet clip info paint quick real sketch
ERM              62.6  0.4   21.6  0.3   50.4  0.1   13.8  0.2   63.6  0.4   52.5  0.4
MA               64.5  0.2   22.7  0.1   53.8  0.1   15.6  0.1   66.0  0.1   55.7  0.1
ENS              67.3  0.4   22.9  0.1   54.2  0.2   15.5  0.2   67.7  0.2   56.7  0.2
DiWA-restricted  65.2  0.3   23.0  0.3   54.0  0.1   15.9  0.1   66.2  0.1   55.5  0.1
DiWA-uniform     63.4  0.2   23.1  0.1   53.9  0.2   15.4  0.2   65.5  0.2   55.1  0.2
@ diwa_lp DomainNet clip info paint quick real sketch
ERM              63.4  0.2   21.1  0.4   50.7  0.3   13.5  0.4   64.8  0.4   52.4  0.1
MA               64.8  0.1   22.3  0.0   54.2  0.1   16.0  0.1   67.4  0.0   55.2  0.1
ENS              66.7  0.4   22.2  0.1   54.1  0.2   15.1  0.2   68.4  0.1   55.7  0.2
DiWA-restricted  66.7  0.2   23.3  0.2   55.3  0.1   16.3  0.2   68.2  0.0   56.2  0.1
DiWA-uniform-M5  65.7  0.5   22.6  0.2   54.4  0.4   15.5  0.5   67.7  0.0   55.5  0.4
DiWA-uniform     65.9  0.4   23.0  0.2   55.0  0.3   16.1  0.2   68.4  0.1   55.7  0.4
"""

if __name__ == "__main__":
    main()
