"""Scores next-domain predictions on domains outside each benchmark, from JSONL run records.

Each record: {dataset|pool, bench, bench_doms, held, seed, arm, acc: {held: a, x:<domain>: a, ...}}
"""
import argparse
import json
import math
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy import stats

from next_domain import LEVELS, tq, zq

INTERVALS = ("seed", "gauss", "tpred")
NAMES = {"seed": "Seed SE", "gauss": "Gaussian", "tpred": "Next-domain (t)"}


def load(paths, methods=None):
    rows = []
    for p in paths:
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                if methods and r["arm"] not in methods:
                    continue
                r["group"] = r.get("pool", r.get("dataset"))
                rows.append(r)
    return rows


def index(rows):
    cells = defaultdict(lambda: defaultdict(dict))
    doms = {}
    for r in rows:
        cells[(r["group"], r["bench"])][(r["held"], r["seed"])][r["arm"]] = r["acc"]
        doms[(r["group"], r["bench"])] = r["bench_doms"]
    return cells, doms


def complete(C, D, methods, seeds):
    return all(m in C.get((h, s), {}) for h in D for s in seeds for m in methods)


def half_widths(Y, se, L):
    D = len(Y)
    sd = np.std(Y, ddof=1)
    return {"seed": zq(L) * se, "gauss": zq(L) * sd, "tpred": tq(L, D - 1) * sd * math.sqrt(1 + 1 / D)}


def bench_scores(C, D, methods, seeds):
    first = C[(D[0], seeds[0])][methods[0]]
    ext = sorted(k[2:] for k in first if k.startswith("x:"))
    cov = {k: {L: [] for L in LEVELS} for k in INTERVALS}
    loo = {k: [] for k in INTERVALS}
    pwin = {"tpred": [], "seed": [], "gauss": []}
    for a, b in combinations(methods, 2):
        def g(h, s, key):
            return 100 * (C[(h, s)][a][key] - C[(h, s)][b][key])
        Y = np.array([np.mean([g(h, s, "held") for s in seeds]) for h in D])
        se = (np.std([np.mean([g(h, s, "held") for h in D]) for s in seeds], ddof=1) / math.sqrt(len(seeds))
              if len(seeds) > 1 else 0.0)
        targets = np.array([np.mean([g(h, s, "x:" + j) for s in seeds]) for h in D for j in ext])
        if not len(targets):
            continue
        for L in LEVELS:
            hw = half_widths(Y, se, L)
            for k in INTERVALS:
                cov[k][L].append(float(np.mean(np.abs(targets - Y.mean()) <= hw[k] + 1e-12)))
        for i in range(len(D)):
            x = np.delete(Y, i)
            hw = half_widths(x, se, 0.95)
            for k in INTERVALS:
                loo[k].append(float(abs(Y[i] - x.mean()) <= hw[k] + 1e-12))
        sd = Y.std(ddof=1)
        won = float(np.mean(targets > 0))
        if sd > 0:
            pwin["tpred"].append(abs(stats.t.cdf(Y.mean() / (sd * math.sqrt(1 + 1 / len(D))), len(D) - 1) - won))
            pwin["gauss"].append(abs(stats.norm.cdf(Y.mean() / sd) - won))
        if se > 0:
            pwin["seed"].append(abs(stats.norm.cdf(Y.mean() / se) - won))
    cv = {k: {L: float(np.mean(v)) for L, v in cov[k].items()} for k in cov}
    ce = {k: float(np.mean([abs(cv[k][L] - L) for L in LEVELS])) for k in cv}
    return dict(cov=cv, ce=ce, loo={k: float(np.mean(v)) for k, v in loo.items()},
                pwin_err={k: float(np.mean(v)) if v else float("nan") for k, v in pwin.items()}, n_ext=len(ext))


def tstat(x):
    x = np.asarray(x, float)
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 1 and x.std() > 0 else float("nan")


def ci95(x):
    x = np.asarray(x, float)
    h = tq(0.95, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return x.mean() - h, x.mean() + h


def evaluate(rows, methods_by_group=None):
    cells, doms = index(rows)
    out = defaultdict(dict)
    for (grp, b), C in sorted(cells.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        D = doms[(grp, b)]
        seeds = sorted({s for _, s in C})
        methods = (methods_by_group or {}).get(grp) or sorted({m for v in C.values() for m in v})
        if len(methods) < 2 or not complete(C, D, methods, seeds):
            continue
        out[grp][b] = bench_scores(C, D, methods, seeds)
    return out


def report(res, pooled=None):
    for grp, benches in res.items():
        bs = list(benches.values())
        print(f"\n{grp}: {len(bs)} benchmarks, {bs[0]['n_ext']} external domain(s) each")
        print(f"  {'interval':18s}" + "".join(f"{int(100 * L):>7d}" for L in LEVELS) + f"{'CE':>8s}{'LOO 95':>8s}{'|P-win|':>9s}")
        for k in INTERVALS:
            c95 = [b["cov"][k][0.95] for b in bs]
            print(f"  {NAMES[k]:18s}" + "".join(f"{100 * np.mean([b['cov'][k][L] for b in bs]):7.1f}" for L in LEVELS)
                  + f"{np.mean([b['ce'][k] for b in bs]):8.3f}{100 * np.mean([b['loo'][k] for b in bs]):8.1f}"
                  + f"{np.nanmean([b['pwin_err'][k] for b in bs]):9.3f}")
        lo, hi = ci95([b["cov"]["tpred"][0.95] for b in bs])
        print(f"  next-domain coverage at 95%: [{100 * lo:.1f}, {100 * hi:.1f}] across benchmarks")
        for base in ("gauss", "seed"):
            m = [b["ce"][base] - b["ce"]["tpred"] for b in bs]
            print(f"  CE({base}) - CE(t): {np.mean(m):+.3f}, t = {tstat(m):.2f}, positive in {sum(x > 0 for x in m)}/{len(m)}")
    if pooled:
        bs = [res[g][b] for g in pooled if g in res for b in res[g]]
        for base in ("gauss", "seed"):
            m = [b["ce"][base] - b["ce"]["tpred"] for b in bs]
            print(f"\npooled {'+'.join(pooled)}: CE({base}) - CE(t) = {np.mean(m):+.3f}, t = {tstat(m):.2f},"
                  f" positive in {sum(x > 0 for x in m)}/{len(m)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--group-methods", default=None, help="json file {group: [methods]}")
    ap.add_argument("--pooled", nargs="*", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    by_group = json.load(open(a.group_methods)) if a.group_methods else None
    res = evaluate(load(a.runs, a.methods), by_group)
    report(res, a.pooled)
    if a.json:
        json.dump({g: {str(b): v for b, v in d.items()} for g, d in res.items()}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
