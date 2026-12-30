"""Weighted evaluation metrics: MSE, Pearson correlation (Rp), and concordance index.

All three metrics accept arbitrary non-negative per-record weights `w` so they can be
used both for unweighted split evaluation (`w = None`) and for paired PMID-cluster
bootstrap resampling (`evaluation/bootstrap.py`, Algorithm S1).
"""
from __future__ import annotations

import math

import numpy as np


def _as_weights(y: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    if w is None:
        return np.ones(len(y), dtype=np.float64)
    wa = np.asarray(w, dtype=np.float64)
    if wa.shape != y.shape:
        raise ValueError(f"Weight shape {wa.shape} does not match y shape {y.shape}")
    return wa


def weighted_mse(y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None = None) -> float:
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(yhat, dtype=np.float64)
    wa = _as_weights(ya, w)
    wsum = float(wa.sum())
    if wsum <= 0.0:
        return math.nan
    diff = ya - pa
    return float(np.sum(wa * diff * diff) / wsum)


def weighted_pearson(y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None = None) -> float:
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(yhat, dtype=np.float64)
    wa = _as_weights(ya, w)
    wsum = float(wa.sum())
    if wsum <= 0.0:
        return math.nan
    my = float(np.sum(wa * ya) / wsum)
    mp = float(np.sum(wa * pa) / wsum)
    dy = ya - my
    dp = pa - mp
    vy = float(np.sum(wa * dy * dy))
    vp = float(np.sum(wa * dp * dp))
    if vy <= 1e-18 or vp <= 1e-18:
        return 0.0
    return float(np.sum(wa * dy * dp) / math.sqrt(vy * vp))


def weighted_cindex(y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None = None) -> float:
    """Exact O(N log N) weighted concordance index excluding tied targets.

    For all pairs `(i, j)` with `y_i < y_j`:
      - weight `w_i * w_j` is added to the denominator;
      - `+w_i * w_j` is added to the numerator if `yhat_i < yhat_j`;
      - `+0.5 * w_i * w_j` is added if `yhat_i == yhat_j`.
    """
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(yhat, dtype=np.float64)
    wa = _as_weights(ya, w)

    keep = wa > 0.0
    if not np.all(keep):
        ya, pa, wa = ya[keep], pa[keep], wa[keep]
    n = len(ya)
    if n < 2:
        return math.nan

    # Coordinate-compress predictions into 1..M
    _, inv_p = np.unique(pa, return_inverse=True)
    ranks = inv_p + 1
    m = int(ranks.max())

    # Fenwick tree (Binary Indexed Tree) storing cumulative weights by prediction rank
    bit = np.zeros(m + 2, dtype=np.float64)
    exact_w = np.zeros(m + 2, dtype=np.float64)

    def bit_add(idx: int, delta: float) -> None:
        while idx <= m:
            bit[idx] += delta
            idx += idx & -idx

    def bit_sum(idx: int) -> float:
        s = 0.0
        while idx > 0:
            s += bit[idx]
            idx -= idx & -idx
        return s

    order = np.argsort(ya, kind="mergesort")
    ys = ya[order]
    rs = ranks[order]
    ws = wa[order]

    concordant = 0.0
    comparable = 0.0
    prefix_weight = 0.0

    # Process groups of identical `y` simultaneously so ties in `y` are excluded
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys[j] == ys[i]:
            j += 1
        if prefix_weight > 0.0:
            for k in range(i, j):
                rk = int(rs[k])
                wk = float(ws[k])
                less_w = bit_sum(rk - 1)
                tie_w = exact_w[rk]
                concordant += wk * (less_w + 0.5 * tie_w)
                comparable += wk * prefix_weight
        for k in range(i, j):
            rk = int(rs[k])
            wk = float(ws[k])
            bit_add(rk, wk)
            exact_w[rk] += wk
            prefix_weight += wk
        i = j

    if comparable <= 0.0:
        return math.nan
    return float(concordant / comparable)


def compute_all_metrics(
    y: np.ndarray,
    yhat: np.ndarray,
    w: np.ndarray | None = None,
) -> dict[str, float]:
    return {
        "mse": weighted_mse(y, yhat, w),
        "rp": weighted_pearson(y, yhat, w),
        "cindex": weighted_cindex(y, yhat, w),
    }
