"""Split-conformal novelty p-values (Eq. 3-5 of the paper).

Nonconformity scores s(x): larger = less conforming to the known classes.
Marginal p-value:   p(x) = (1 + #{i in cal : s_i >= s(x)}) / (n_cal + 1)
Mondrian p-value:   same, with the calibration set restricted to the group kappa(x_i) = kappa(x),
                    kappa = closed-set predicted class (a function of x only, so validity holds per group).
Flag x as unknown when p(x) <= alpha; for exchangeable known data, P(flag) <= alpha.
"""
from __future__ import annotations

import numpy as np


def marginal_pvalues(cal_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    c = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = len(c)
    # number of cal scores >= s  = n - searchsorted(c, s, 'left')
    ge = n - np.searchsorted(c, np.asarray(test_scores, dtype=np.float64), side="left")
    return (1.0 + ge) / (n + 1.0)


def mondrian_pvalues(cal_scores, cal_groups, test_scores, test_groups, min_group: int = 50):
    """Mondrian (group-conditional) p-values; groups with fewer than min_group calibration
    points fall back to the marginal p-value (recorded in the returned mask)."""
    p = marginal_pvalues(cal_scores, test_scores)
    fallback = np.ones(len(test_scores), dtype=bool)
    for g in np.unique(test_groups):
        m_cal = cal_groups == g
        if m_cal.sum() < min_group:
            continue
        m = test_groups == g
        p[m] = marginal_pvalues(cal_scores[m_cal], test_scores[m])
        fallback[m] = False
    return p, fallback


class ECDFCombiner:
    """Combine several scores through their empirical CDF values, by the mean (mode='mean') or the
    maximum (mode='max', a union rule: a flow is extreme if any component is extreme); the ECDFs are fitted on
    a fold that is disjoint from the conformal calibration set, so the combined score is a fixed
    function at calibration time and conformal validity is preserved."""

    def __init__(self, mode: str = "mean"):
        self.mode = mode

    def fit(self, score_matrix: np.ndarray):
        self.ref = [np.sort(score_matrix[:, j]) for j in range(score_matrix.shape[1])]
        return self

    def transform(self, score_matrix: np.ndarray) -> np.ndarray:
        u = [np.searchsorted(r, score_matrix[:, j], side="right") / len(r) for j, r in enumerate(self.ref)]
        return np.max(u, axis=0) if self.mode == "max" else np.mean(u, axis=0)
