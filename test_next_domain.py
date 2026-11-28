"""Checks of the method, the closed forms and the published-table evaluation. Run: python test_next_domain.py"""
import math

import numpy as np

import theory
from evaluate import PUBLISHED, comparisons, loo, parse_tables, versus_erm
from next_domain import conformal_contains, next_domain, predict_all


def test_officehome_example():
    g = np.array([65.3, 54.4, 76.5, 78.4]) - np.array([61.3, 52.4, 75.8, 76.6])
    (lo, hi), p = next_domain(g, 0.9)
    assert abs(lo + 1.49) < 0.005 and abs(hi - 5.74) < 0.005 and abs(p - 0.87) < 0.005


def test_exact_coverage():
    rng = np.random.default_rng(0)
    for D in (3, 4, 6):
        Y = theory.simulate_gains(rng, 200_000, D, 3, 1.0, 2.0, 1.0).mean(2)
        x, y = Y[:, :D], Y[:, D]
        inside = np.abs(y - x.mean(1)) <= theory.tq(0.95, D - 1) * x.std(1, ddof=1) * math.sqrt(1 + 1 / D)
        assert abs(inside.mean() - 0.95) < 0.003, (D, inside.mean())


def test_closed_forms():
    assert abs(100 * theory.seed_coverage(4, 1, 0) - 61.9) < 0.05
    assert abs(100 * theory.gauss_coverage(4) - 82.2) < 0.05
    assert abs(100 * theory.gauss_coverage(6) - 87.1) < 0.05
    assert abs(theory.ratio_for_pwin(4) - 1.83) < 0.005
    assert theory.seed_coverage(4, 10, 0.25) < theory.seed_coverage(4, 3, 0.25)


def test_conformal_unbounded():
    x = np.array([0.3, -1.2, 0.8, 2.0])
    assert conformal_contains(x, 1e6, 0.95)
    assert not conformal_contains(x, 1e6, 0.75)


def test_predict_all_shapes():
    iv, pr, w = predict_all(np.array([1.0, 2.0, -0.5]), np.array([0.2, 0.3, 0.1]), 0.4)
    assert set(w) >= {"seed", "gauss", "tpred", "boot", "meta", "conf"}
    assert 0 < pr["tpred"] < 1


def test_published_coverage():
    tab = parse_tables(PUBLISHED)
    cells = comparisons(tab)
    assert len(cells) == 1000
    cov = loo(cells)[0]
    assert abs(100 * np.mean(cov["tpred"][0.95]) - 95.9) < 0.05
    assert abs(100 * np.mean(cov["seed"][0.95]) - 53.4) < 0.05
    assert abs(100 * np.mean(cov["gauss"][0.95]) - 79.1) < 0.05


def test_domainbed_board():
    rows = versus_erm(parse_tables(PUBLISHED))
    db = {}
    for r in rows:
        if r["proto"] == "domainbed":
            db.setdefault(r["alg"], []).append(r["pwin"])
    means = {k: np.mean(v) for k, v in db.items()}
    assert len(means) == 16 and sum(v < 0.5 for v in means.values()) == 11
    assert max(means, key=means.get) == "CORAL"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
