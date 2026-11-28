"""Synthetic population of exchangeable domains: DG methods trained leave-one-domain-out on four-domain
benchmarks, and next-domain predictions scored on the domains outside each benchmark. CPU only."""
import argparse
import hashlib
import itertools
import json
import math
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn

from dg_methods import build
from next_domain import LEVELS, METHODS, NAMES, PROBS, contains, predict_all

CONFIG = dict(channels=8, length=16, classes=5, template_amplitude=0.5, style_gain_sd=0.3, style_bias_sd=0.4,
              channel_mix_sd=0.12, max_shift=2, noise_range=[0.8, 1.3], spurious_sd=0.6, prior_concentration=4.0,
              n_train=600, n_eval=1000, pool=16, benchmarks=12, domains_per_benchmark=4, seeds=[0, 1, 2],
              methods=["erm", "coral", "dsu", "mixup", "groupdro"], steps=300, batch_per_domain=32, lr=3e-3,
              hidden=64, design_seed=2027)
_CACHE = {}


@lru_cache(maxsize=None)
def templates(C, L, K, amplitude, seed):
    r = np.random.default_rng(seed)
    T = r.standard_normal((K, C, L))
    k = np.array([1, 2, 3, 2, 1.0]) / 9
    T = np.stack([[np.convolve(np.r_[t[-2:], t, t[:2]], k, "valid") for t in Tk] for Tk in T])
    T /= T.std(axis=(1, 2), keepdims=True)
    return amplitude * T, r.choice([-1.0, 1.0], size=(K, L))


def domain(d, split, cfg):
    if (d, split) in _CACHE:
        return _CACHE[(d, split)]
    C, L, K = cfg["channels"], cfg["length"], cfg["classes"]
    T, codes = templates(C, L, K, cfg["template_amplitude"], cfg["design_seed"])
    r = np.random.default_rng([cfg["design_seed"], 1, d])
    gain = np.exp(r.normal(0, cfg["style_gain_sd"], C))
    bias = r.normal(0, cfg["style_bias_sd"], C)
    mix = np.eye(C) + r.normal(0, cfg["channel_mix_sd"], (C, C))
    shift = int(r.integers(-cfg["max_shift"], cfg["max_shift"] + 1))
    noise = r.uniform(*cfg["noise_range"])
    spurious = r.normal(0, cfg["spurious_sd"])
    prior = r.dirichlet(cfg["prior_concentration"] * np.ones(K))
    n = cfg["n_train"] if split == "train" else cfg["n_eval"]
    rs = np.random.default_rng([cfg["design_seed"], 2 if split == "train" else 3, d])
    y = rs.choice(K, n, p=prior)
    x = gain[None, :, None] * np.roll(T[y], shift, -1) + bias[None, :, None]
    x = np.einsum("ij,njl->nil", mix, x) + noise * rs.standard_normal((n, C, L))
    x[:, -1] += spurious * codes[y]
    _CACHE[(d, split)] = (torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.int64)))
    return _CACHE[(d, split)]


def mlp(C, L, H):
    return nn.Sequential(nn.Flatten(), nn.Linear(C * L, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())


def train_fold(sources, seed, cfg):
    torch.set_num_threads(1)
    C, L, K, H = cfg["channels"], cfg["length"], cfg["classes"], cfg["hidden"]
    src = [domain(d, "train", cfg) for d in sources]
    evals = [domain(d, "eval", cfg) for d in range(cfg["pool"])]
    key = zlib.crc32(f"{seed}|{sources}".encode())
    batches = torch.from_numpy(np.random.default_rng(key).integers(
        0, cfg["n_train"], (cfg["steps"], len(sources), cfg["batch_per_domain"])))
    out = {}
    for method in cfg["methods"]:
        torch.manual_seed(key)
        algo = build(method, mlp(C, L, H), nn.Linear(H, K), len(sources), seed=key % 2 ** 31)
        opt = torch.optim.Adam(algo.parameters(), lr=cfg["lr"])
        algo.train()
        for step in range(cfg["steps"]):
            xs = [x[batches[step, i]] for i, (x, _) in enumerate(src)]
            ys = [y[batches[step, i]] for i, (_, y) in enumerate(src)]
            loss = algo.loss(xs, ys, step)
            opt.zero_grad()
            loss.backward()
            opt.step()
        algo.eval()
        with torch.no_grad():
            out[method] = np.array([(algo(x).argmax(1) == y).float().mean().item() for x, y in evals])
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


def run(jobs, cfg, workers):
    acc, t0 = {}, time.time()
    step = max(1, len(jobs) // 10)

    def collect(res):
        sources, seed, out = res
        acc[(sources, seed)] = out
        if len(acc) % step == 0 or len(acc) == len(jobs):
            print(f"  trained {len(acc)}/{len(jobs)} fold models ({time.time() - t0:.0f} s)", flush=True)

    if workers <= 1:
        for s, sd in jobs:
            collect(train_fold(s, sd, cfg))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for f in as_completed([ex.submit(train_fold, s, sd, cfg) for s, sd in jobs]):
                collect(f.result())
    return acc


def tstat(x):
    x = np.asarray(x, float)
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 1 and x.std() > 0 else float("nan")


def analyse(acc, benches, cfg):
    S, pool = len(cfg["seeds"]), cfg["pool"]
    pairs = list(itertools.combinations(cfg["methods"], 2))
    per_bench, widths = [], {p: [] for p in METHODS}
    brier = {p: [] for p in PROBS}
    for b in benches:
        ext = [j for j in range(pool) if j not in b]
        cov = {p: {L: [] for L in LEVELS} for p in METHODS}
        for A, B in pairs:
            G = np.stack([np.stack([100 * (acc[(fold(b, h), s)][A] - acc[(fold(b, h), s)][B]) for s in cfg["seeds"]])
                          for h in b])
            perseed = np.stack([G[i, :, h] for i, h in enumerate(b)])
            Y = perseed.mean(1)
            targets = G[:, :, ext].mean(1).ravel()
            se = perseed.mean(0).std(ddof=1) / math.sqrt(S)
            iv, pr, w95 = predict_all(Y, perseed.var(1, ddof=1) / S, se)
            for p in METHODS:
                for L in LEVELS:
                    cov[p][L].append(np.mean([contains(iv[L][p], t, L) for t in targets]))
                if p in w95:
                    widths[p].append(w95[p])
            won = (targets > 0).astype(float)
            for p in PROBS:
                if pr[p] is not None:
                    brier[p].append(np.mean((pr[p] - won) ** 2))
        per_bench.append({p: {L: float(np.mean(cov[p][L])) for L in LEVELS} for p in METHODS})
    ce = [{p: float(np.mean([abs(cb[p][L] - L) for L in LEVELS])) for p in METHODS} for cb in per_bench]
    return per_bench, ce, widths, brier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    cfg = dict(CONFIG)
    if a.quick:
        cfg.update(benchmarks=4, steps=150)
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    benches = make_benchmarks(cfg)
    jobs = sorted({(fold(b, h), s) for b in benches for h in b for s in cfg["seeds"]})
    print(f"design {digest}: pool {cfg['pool']} domains, {len(benches)} benchmarks, {len(jobs)} fold models x "
          f"{len(cfg['methods'])} methods")
    acc = run(jobs, cfg, a.workers)
    per_bench, ce, widths, brier = analyse(acc, benches, cfg)
    print(f"\n{'interval':24s}" + "".join(f"{int(100 * L):>7d}" for L in LEVELS) + f"{'CE':>8s}{'width':>8s}{'Brier':>8s}  ours better")
    for p in METHODS:
        cv = [100 * np.mean([cb[p][L] for cb in per_bench]) for L in LEVELS]
        marg = np.array([c[p] - c["tpred"] for c in ce])
        better = "" if p == "tpred" else f"{(marg > 0).sum()}/{len(marg)}  t = {tstat(marg):.2f}"
        w = np.median(widths[p]) if widths[p] else float("nan")
        print(f"{NAMES[p]:24s}" + "".join(f"{c:7.1f}" for c in cv) + f"{np.mean([c[p] for c in ce]):8.3f}"
              + ("     inf" if math.isinf(w) else f"{w:8.1f}") + (f"{np.mean(brier[p]):8.3f}" if brier.get(p) else " " * 8)
              + f"  {better}")
    if a.json:
        json.dump({"design": digest, "per_bench": per_bench, "ce": ce}, open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
