"""Leave-one-domain-out evaluation on published per-domain DG results.

Each domain of each comparison is held out in turn and predicted from the remaining domains.
Reports coverage, calibration error, interval width and Brier score for every estimator, then
P(win) of every algorithm against ERM.
"""
import itertools
import math
from collections import defaultdict

import numpy as np

from next_domain import LEVELS, METHODS, NAMES, PROBS, contains, next_domain, predict_all, tq


def parse_tables(text):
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


def comparisons(tab):
    out = []
    for (proto, ds), t in tab.items():
        for a, b in itertools.combinations(sorted(t["algs"]), 2):
            (xa, sa), (xb, sb) = t["algs"][a], t["algs"][b]
            out.append(dict(g=xa - xb, var=sa ** 2 + sb ** 2, ds=ds))
    return out


def loo(cells):
    cov = {p: {L: [] for L in LEVELS} for p in METHODS}
    cov_ds = {p: defaultdict(list) for p in METHODS}
    width = {p: [] for p in METHODS}
    prob, outcome = {p: [] for p in PROBS}, []
    for c in cells:
        g, D = c["g"], len(c["g"])
        for d in range(D):
            keep = np.arange(D) != d
            x, v = g[keep], c["var"][keep]
            se = math.sqrt(v.sum()) / (D - 1)
            iv, pr, w95 = predict_all(x, v, se)
            for p in METHODS:
                for L in LEVELS:
                    hit = contains(iv[L][p], g[d], L)
                    if hit is not None:
                        cov[p][L].append(hit)
                        cov_ds[p][(c["ds"], L)].append(hit)
                if p in w95:
                    width[p].append(w95[p])
            if g[d] != 0 and all(pr[p] is not None and np.isfinite(pr[p]) for p in PROBS):
                for p in PROBS:
                    prob[p].append(pr[p])
                outcome.append(float(g[d] > 0))
    return cov, cov_ds, width, prob, np.array(outcome)


def ece(p, o):
    p, o = np.asarray(p), np.asarray(o)
    b = np.clip(np.digitize(p, np.linspace(0, 1, 11)) - 1, 0, 9)
    return float(sum(abs(p[b == k].mean() - o[b == k].mean()) * (b == k).sum()
                     for k in range(10) if (b == k).sum()) / len(p))


def versus_erm(tab):
    rows = []
    for (proto, ds), t in tab.items():
        erm, erm_se = t["algs"]["ERM"]
        for alg, (acc, se) in t["algs"].items():
            if alg == "ERM":
                continue
            g = acc - erm
            sem = math.sqrt((se ** 2 + erm_se ** 2).sum()) / len(g)
            (lo, hi), pw = next_domain(g, 0.9)
            rows.append(dict(proto=proto, ds=ds, alg=alg, gain=g.mean(), z=g.mean() / sem, pwin=pw,
                             lo=lo, hi=hi, s=g.std(ddof=1)))
    return rows


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = {"coverage": {}, "prob": {}, "board": []}
    tab = parse_tables(PUBLISHED)
    cells = comparisons(tab)
    print(f"{len(tab)} tables, {len(cells)} comparisons, {sum(len(c['g']) for c in cells)} held-out predictions\n")

    cov, cov_ds, width, prob, outcome = loo(cells)
    brier = {p: float(np.mean((np.array(prob[p]) - outcome) ** 2)) for p in PROBS}
    print(f"{'estimator':24s}" + "".join(f"{int(100 * L):>7d}" for L in LEVELS) + f"{'CE':>8s}{'width':>8s}{'Brier':>8s}")
    for p in METHODS:
        cv = [float(np.mean(cov[p][L])) for L in LEVELS]
        ce = np.mean([abs(c - L) for c, L in zip(cv, LEVELS)])
        w = np.median(width[p])
        out["coverage"][p] = {"levels": list(LEVELS), "cov": cv, "ce": float(ce), "width": float(w)}
        print(f"{NAMES[p]:24s}" + "".join(f"{100 * c:7.1f}" for c in cv)
              + f"{ce:8.3f}{w:8.1f}" + (f"{brier[p]:8.3f}" if p in brier else ""))
    print(f"{NAMES['wins']:24s}" + " " * 44 + f"{brier['wins']:8.3f}")
    out["prob"] = {p: [float(v) for v in prob[p]] for p in PROBS}
    out["outcome"] = outcome.tolist()
    print("\nECE of P(gain > 0): " + ", ".join(f"{NAMES[p]} {ece(prob[p], outcome):.3f}" for p in PROBS))

    rows = versus_erm(tab)
    by = defaultdict(dict)
    for r in rows:
        by[(r["proto"], r["alg"])][r["ds"]] = r
    order = ("PACS", "VLCS", "OfficeHome", "TerraIncognita", "DomainNet")
    board = sorted(((k, np.mean([d[x]["pwin"] for x in order]), np.mean([d[x]["gain"] for x in order]))
                    for k, d in by.items() if len(d) == 5 and k[0] in ("domainbed", "swad", "diwa_random")),
                   key=lambda z: -z[1])
    print(f"\nP(win) against ERM on a new domain (mean over five datasets)")
    print(f"{'method':26s}{'gain':>7s}" + "".join(f"{x[:6]:>8s}" for x in order) + f"{'mean':>8s}")
    for k, pw, gain in board:
        name = k[1] + {"domainbed": "", "swad": " (SWAD)", "diwa_random": " (DiWA)"}[k[0]]
        out["board"].append({"name": name, "gain": float(gain), "mean": float(pw),
                             "per_dataset": [float(by[k][x]["pwin"]) for x in order]})
        print(f"{name:26s}{gain:+7.2f}" + "".join(f"{by[k][x]['pwin']:8.2f}" for x in order) + f"{pw:8.2f}")
    db = [pw for k, pw, _ in board if k[0] == "domainbed"]
    print(f"\n{sum(p < 0.5 for p in db)} of {len(db)} DomainBed algorithms have mean P(win) < 0.5")

    med_s = float(np.median([r["s"] for r in rows if r["proto"] == "domainbed"]))
    for D in (4, 6, 10, 20):
        print(f"gain needed for P(win) >= 0.9 with D = {D:2d}: {tq(0.8, D - 1) * math.sqrt(1 + 1 / D) * med_s:.2f} pp")
    if args.json:
        json.dump(out, open(args.json, "w"))


# Per-domain test accuracy (%) and standard error over three trials, training-domain validation:
# DomainBed v1 (arXiv:2007.01434v1), DomainBed as tabulated by Fishr (arXiv:2109.02934),
# SWAD (arXiv:2102.08604) and DiWA (arXiv:2205.09739).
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
