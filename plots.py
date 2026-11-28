"""Figures from the outputs of evaluate.py and external_eval.py.

    python evaluate.py --json published.json
    python plots.py published.json --out figs
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

COLORS = {"tpred": "#2C6FB7", "gauss": "#1FA67A", "seed": "#E5652E", "boot": "#8E6BB0", "meta": "#7A7A7A",
          "conf": "#B8860B", "wins": "#444444"}
LABELS = {"tpred": "Next-domain (t)", "gauss": "Gaussian", "seed": "Seed SE", "boot": "Bootstrap",
          "meta": "Random-effects PI", "conf": "Conformal", "wins": "Win count"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3, lw=0.6)


def coverage_plot(res, path, keys=("tpred", "gauss", "seed", "boot")):
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    levels = [100 * L for L in res["coverage"]["tpred"]["levels"]]
    ax.plot(levels, levels, "k--", lw=1, label="nominal")
    for k in keys:
        if k in res["coverage"]:
            ax.plot(levels, [100 * c for c in res["coverage"][k]["cov"]], "o-", color=COLORS[k], label=LABELS[k])
    ax.set_xlabel("nominal level (%)")
    ax.set_ylabel("coverage of held-out gain (%)")
    ax.set_xticks(levels)
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def reliability(p, o, bins=10, min_n=20):
    p, o = np.asarray(p), np.asarray(o)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    xs, ys = [], []
    for b in range(bins):
        sel = idx == b
        if sel.sum() >= min_n:
            xs.append(p[sel].mean())
            ys.append(o[sel].mean())
    return np.array(xs), np.array(ys)


def reliability_plot(res, path, keys=("tpred", "seed")):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    o = res["outcome"]
    for k in keys:
        x, y = reliability(res["prob"][k], o)
        ax.plot(x, y, "o-", color=COLORS[k], label=LABELS[k])
    ax.set_xlabel("predicted P(gain > 0)")
    ax.set_ylabel("observed frequency")
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pwin_plot(res, path):
    board = sorted(res["board"], key=lambda r: r["mean"])
    fig, ax = plt.subplots(figsize=(5.2, 0.24 * len(board) + 1.0))
    for i, r in enumerate(board):
        ax.plot([min(r["per_dataset"]), max(r["per_dataset"])], [i, i], color="#DDDDDD", lw=4, solid_capstyle="round")
        ax.scatter(r["per_dataset"], [i] * len(r["per_dataset"]), s=10, color="#8DB4E2", zorder=2)
        ax.scatter([r["mean"]], [i], s=40, color=COLORS["tpred"], zorder=3)
        ax.text(1.03, i, f"{r['gain']:+.1f}", va="center", fontsize=7)
    ax.set_yticks(range(len(board)))
    ax.set_yticklabels([r["name"] for r in board], fontsize=7)
    for v, ls in ((0.5, "--"), (0.9, ":")):
        ax.axvline(v, color="grey", ls=ls, lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(win) against ERM on a new domain")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def theory_plot(path, D=4):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    S = np.arange(1, 31)
    for rho, ls in ((0, "-"), (0.25, "--"), (1, ":")):
        a.plot(S, [2 * stats.norm.cdf(1.96 / math.sqrt((D + 1) * (1 + s * rho))) - 1 for s in S], ls, color=COLORS["seed"],
               label=f"rho = {rho}")
    a.axhline(0.95, color="grey", ls=":", lw=0.8)
    a.set_xlabel("seeds per domain S")
    a.set_ylabel(f"coverage (D = {D})")
    a.legend(frameon=False, fontsize=7)
    Ds = np.arange(3, 41)
    for r, ls in ((2, "-"), (1, "--"), (0.5, ":")):
        b.plot(Ds, [stats.t.cdf(r / math.sqrt(1 + 1 / d), d - 1) for d in Ds], ls, color=COLORS["tpred"],
               label=f"mean/s = {r}")
    b.set_xlabel("domains D")
    b.set_ylabel("P(win)")
    b.legend(frameon=False, fontsize=7)
    for ax in (a, b):
        style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def external_plot(ext, path):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    groups = list(ext)
    w = 0.25
    for j, k in enumerate(("seed", "gauss", "tpred")):
        vals = [100 * np.mean([b["cov"][k]["0.95"] for b in ext[g].values()]) for g in groups]
        ax.bar(np.arange(len(groups)) + (j - 1) * w, vals, w, color=COLORS[k], label=LABELS[k])
    ax.axhline(95, color="k", ls="--", lw=0.8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel("coverage at 95% on new domains (%)")
    style(ax)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("published")
    ap.add_argument("--external", default=None)
    ap.add_argument("--out", default="figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = json.load(open(a.published))
    coverage_plot(res, os.path.join(a.out, "coverage.pdf"))
    reliability_plot(res, os.path.join(a.out, "reliability.pdf"))
    pwin_plot(res, os.path.join(a.out, "pwin.pdf"))
    theory_plot(os.path.join(a.out, "theory.pdf"))
    if a.external:
        external_plot(json.load(open(a.external)), os.path.join(a.out, "external.pdf"))
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
