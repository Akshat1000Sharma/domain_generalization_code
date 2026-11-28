"""Closed forms for interval coverage under the exchangeable-domain model, checked by Monte Carlo."""
import argparse
import math

import numpy as np
from scipy import stats

from next_domain import LEVELS, conformal_contains, next_domain, tq, zq

Z95 = zq(0.95)


def seed_coverage(D, S, rho, z=Z95):
    return 2 * stats.norm.cdf(z / math.sqrt((D + 1) * (1 + S * rho))) - 1


def gauss_coverage(D, level=0.95):
    return 2 * stats.t.cdf(zq(level) / math.sqrt(1 + 1 / D), D - 1) - 1


def conformal_max_level(D):
    return D / (D + 1)


def ratio_for_pwin(D, p=0.9):
    return tq(2 * p - 1, D - 1) * math.sqrt(1 + 1 / D)


def gain_needed(D, s, p=0.9):
    return ratio_for_pwin(D, p) * s


def fresh_seed_coverage(D, p, ratio, level=0.95, S=3):
    E = ratio + (1 - p) / S
    V = (1 + 1 / D) * ratio + (1 + (1 + (D - 1) * p) / D) / S
    return 2 * stats.t.cdf(tq(level, D - 1) * math.sqrt((1 + 1 / D) * E / V), D - 1) - 1


def simulate_gains(rng, R, D, S, mu=0.0, tau=1.0, sigma=1.0):
    g = mu + tau * rng.standard_normal((R, D + 1, 1)) + sigma * rng.standard_normal((R, D + 1, S))
    return g


def check_exact(rng, R=100_000):
    rows = []
    for D in (3, 4, 6, 10):
        for mu, tau, sig, S in ((0.0, 0.0, 1.0, 1), (2.0, 1.0, 0.5, 3), (-1.0, 3.0, 2.0, 10)):
            Y = simulate_gains(rng, R, D, S, mu, tau, sig).mean(2)
            x, y = Y[:, :D], Y[:, D]
            dev, sc = np.abs(y - x.mean(1)), x.std(1, ddof=1) * math.sqrt(1 + 1 / D)
            rows.append((D, mu, tau, sig, S, [float(np.mean(dev <= tq(L, D - 1) * sc)) for L in LEVELS]))
    return rows


def check_estimators(rng, D, S, rho, R=100_000):
    g = simulate_gains(rng, R, D, S, 0.0, math.sqrt(rho), 1.0)
    Y = g.mean(2)
    x, y = Y[:, :D], Y[:, D]
    d = np.abs(y - x.mean(1))
    s = x.std(1, ddof=1)
    se = g[:, :D, :].mean(1).std(1, ddof=1) / math.sqrt(S) if S > 1 else np.full(R, math.nan)
    return {"seed_known": float(np.mean(d <= Z95 / math.sqrt(D * S))),
            "seed_est": float(np.mean(d <= Z95 * se)),
            "gauss": float(np.mean(d <= Z95 * s)),
            "tpred": float(np.mean(d <= tq(0.95, D - 1) * s * math.sqrt(1 + 1 / D)))}


def check_bootstrap(seed=20261021, R=4000, B=1000, D=4):
    rb = np.random.default_rng(seed)
    g = rb.standard_normal((R, D))
    new = rb.standard_normal(R)
    lo, hi = np.empty(R), np.empty(R)
    for c in range(0, R, 500):
        idx = rb.integers(0, D, size=(500, B, D))
        bm = np.take_along_axis(np.broadcast_to(g[c:c + 500, None, :], (500, B, D)), idx, 2).mean(2)
        lo[c:c + 500], hi[c:c + 500] = np.percentile(bm, [2.5, 97.5], axis=1)
    return float(np.mean((lo <= 0) & (0 <= hi))), float(np.mean((lo <= new) & (new <= hi)))


def check_conformal(rng, D=4):
    x = rng.standard_normal(D)
    far = (-1e6, 1e6)
    return all(conformal_contains(x, y, 0.95) for y in far), any(conformal_contains(x, y, 0.75) for y in far)


def check_posterior(rng, gains, R=2_000_000):
    gains = np.asarray(gains, float)
    D, xb, s = len(gains), gains.mean(), gains.std(ddof=1)
    w2 = (D - 1) * s ** 2 / rng.chisquare(D - 1, R)
    mu = xb + np.sqrt(w2 / D) * rng.standard_normal(R)
    ynew = mu + np.sqrt(w2) * rng.standard_normal(R)
    return np.quantile(ynew, [0.05, 0.95]), float(np.mean(stats.norm.cdf(mu / np.sqrt(w2)))), next_domain(gains, 0.9)


def check_shared_seeds(rng, ratio, p, R=100_000, S=3, D=4):
    out = {}
    for case in ("shared", "fresh"):
        C = (1 - p) * np.eye(D + 1) + p * np.ones((D + 1, D + 1))
        if case == "fresh":
            C[D, :D] = C[:D, D] = 0.0
        eta = np.einsum("ij,rsj->rsi", np.linalg.cholesky(C), rng.standard_normal((R, S, D + 1)))
        Y = (math.sqrt(ratio) * rng.standard_normal((R, 1, D + 1)) + eta).mean(1)
        x, y = Y[:, :D], Y[:, D]
        out[case] = float(np.mean(np.abs(y - x.mean(1)) <= tq(0.95, D - 1) * x.std(1, ddof=1) * math.sqrt(1 + 1 / D)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    print("Coverage of the next-domain range (should equal the nominal level)")
    for D, mu, tau, sig, S, cov in check_exact(rng, args.reps):
        print(f"  D={D:2d} mu={mu:+.0f} tau={tau:.0f} sigma={sig:.1f} S={S:2d}  " + "  ".join(f"{100 * c:5.1f}" for c in cov))

    print("\nCoverage at 95% of the gain on a new domain: formula / simulation")
    print(f"  {'D':>2s} {'S':>3s} {'rho':>5s} {'seed(formula)':>14s} {'seed(SE known)':>15s} {'seed(SE est.)':>14s}"
          f" {'gauss(formula)':>15s} {'gauss':>7s} {'t-range':>8s}")
    for D in (4, 6):
        for S in (3, 10):
            for rho in (0.0, 0.25, 1.0):
                m = check_estimators(rng, D, S, rho, args.reps)
                print(f"  {D:2d} {S:3d} {rho:5.2f} {100 * seed_coverage(D, S, rho):14.1f} {100 * m['seed_known']:15.1f}"
                      f" {100 * m['seed_est']:14.1f} {100 * gauss_coverage(D):15.1f} {100 * m['gauss']:7.1f} {100 * m['tpred']:8.1f}")

    print("\nUpper limit of the seed-level interval: D=3 {:.1f}%, D=4 {:.1f}%".format(
        100 * seed_coverage(3, 1, 0), 100 * seed_coverage(4, 1, 0)))
    print("Seed-level coverage at D=4, rho=0.25 as seeds grow: " + ", ".join(
        f"S={S}: {100 * seed_coverage(4, S, 0.25):.1f}%" for S in (1, 3, 10, 30, 100, 1000)))
    print("Gaussian plug-in at 95%: " + ", ".join(f"D={D}: {100 * gauss_coverage(D):.1f}%" for D in (3, 4, 6)))
    print("Largest finite conformal level: " + ", ".join(f"D={D}: {100 * conformal_max_level(D):.1f}%" for D in (4, 6)))
    whole, finite = check_conformal(rng)
    print(f"Conformal set from 4 domains: whole line at 95% = {whole}, bounded at 75% = {not finite}")
    cm, cn = check_bootstrap()
    print(f"Bootstrap over 4 domains at 95%: covers the mean {100 * cm:.1f}%, a new domain {100 * cn:.1f}%")
    print("Ybar/s needed for P(win) >= 0.9: " + ", ".join(f"D={D}: {ratio_for_pwin(D):.2f}" for D in (4, 6, 10, 20)))

    q, e_pi, ((lo, hi), pw) = check_posterior(rng, [4.0, 2.0, 0.7, 1.8])
    print(f"\nReference-prior posterior, CORAL vs ERM on OfficeHome: 90% interval [{q[0]:+.2f}, {q[1]:+.2f}]"
          f" vs closed form [{lo:+.2f}, {hi:+.2f}]; E[pi] = {e_pi:.4f} vs P(win) = {pw:.4f}")

    print("\nShared-seed correlation (D=4, S=3), coverage at 95%: shared / fresh (closed form)")
    for ratio in (10.0, 1.0, 0.1):
        cells = []
        for p in (0.0, 0.25, 0.5, 0.75):
            r = check_shared_seeds(rng, ratio, p, args.reps)
            cells.append(f"{100 * r['shared']:.1f}/{100 * r['fresh']:.1f} ({100 * fresh_seed_coverage(4, p, ratio):.1f})")
        print(f"  tau2/sigma2={ratio:<5g} " + "  ".join(cells))


if __name__ == "__main__":
    main()
