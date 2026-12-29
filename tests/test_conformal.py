import numpy as np
from owids.conformal import marginal_pvalues, mondrian_pvalues


def test_validity():
    rng = np.random.default_rng(0)
    fprs = []
    for _ in range(200):
        cal, te = rng.normal(size=500), rng.normal(size=2000)
        fprs.append((marginal_pvalues(cal, te) <= 0.05).mean())
    assert abs(np.mean(fprs) - 0.05) < 0.005


def test_mondrian_validity():
    rng = np.random.default_rng(1)
    fprs = []
    for _ in range(100):
        g_cal, g_te = rng.integers(0, 3, 900), rng.integers(0, 3, 3000)
        cal = rng.normal(size=900) + 3 * g_cal
        te = rng.normal(size=3000) + 3 * g_te
        p, _ = mondrian_pvalues(cal, g_cal, te, g_te)
        fprs.append([(p[g_te == g] <= 0.1).mean() for g in range(3)])
    assert np.all(np.abs(np.mean(fprs, 0) - 0.1) < 0.01)
