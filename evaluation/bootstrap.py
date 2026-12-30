#!/usr/bin/env python3
"""Paired PMID-cluster bootstrap across split seeds (Supporting Information Algorithm S1).

Pools all distinct test PMIDs appearing across the `S` evaluation splits (`S = 10`),
draws `N_b = 2,000` multinomial paper-weight vectors `c ~ Multinomial(P; 1/P, ..., 1/P)`,
computes weighted metric differences within each split using each paper's draw count as
record weight, and averages across splits to produce 95% confidence intervals and
two-sided p-values accounting for both within-paper correlation and cross-split paper reuse.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from typing import Any

import numpy as np

from evaluation.metrics import weighted_cindex, weighted_mse, weighted_pearson


def paired_pmid_bootstrap(
    splits: list[dict[str, np.ndarray]],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Run paired PMID-cluster bootstrap comparing `yhat_a` minus `yhat_b`.

    Args:
        splits: List of dicts, one per split seed, each containing aligned 1-D arrays:
            `pmid` (str), `y` (float), `yhat_a` (float), `yhat_b` (float).
        n_boot: Number of bootstrap replicates (default 2,000).
        seed: Random seed for `np.random.default_rng` (default 0).

    Returns:
        Dict keyed by `"mse"`, `"rp"`, `"cindex"`, each holding:
          `mean_a`, `mean_b`, `sd_a`, `sd_b`, `diff` (mean_a - mean_b),
          `ci_low`, `ci_high`, `p_value`.
    """
    if not splits:
        raise ValueError("`splits` must be a non-empty list")

    # Build global PMID index across all splits
    all_pmids = sorted({str(p) for sp in splits for p in sp["pmid"]})
    pmid_to_idx = {p: i for i, p in enumerate(all_pmids)}
    n_papers = len(all_pmids)

    prepared = []
    for sp in splits:
        y = np.asarray(sp["y"], dtype=np.float64)
        pa = np.asarray(sp["yhat_a"], dtype=np.float64)
        pb = np.asarray(sp["yhat_b"], dtype=np.float64)
        pidx = np.array([pmid_to_idx[str(p)] for p in sp["pmid"]], dtype=np.int64)
        prepared.append((y, pa, pb, pidx))

    # Observed unweighted per-split metrics
    metric_fns = {
        "mse": weighted_mse,
        "rp": weighted_pearson,
        "cindex": weighted_cindex,
    }
    obs_a: dict[str, list[float]] = {k: [] for k in metric_fns}
    obs_b: dict[str, list[float]] = {k: [] for k in metric_fns}
    for y, pa, pb, _ in prepared:
        for k, fn in metric_fns.items():
            obs_a[k].append(fn(y, pa, None))
            obs_b[k].append(fn(y, pb, None))

    # Bootstrap replicates
    rng = np.random.default_rng(seed)
    probs = np.full(n_papers, 1.0 / n_papers, dtype=np.float64)
    boot_diffs: dict[str, np.ndarray] = {k: np.empty(n_boot, dtype=np.float64) for k in metric_fns}

    for b in range(n_boot):
        counts = rng.multinomial(n_papers, probs)
        split_d: dict[str, list[float]] = {k: [] for k in metric_fns}
        for y, pa, pb, pidx in prepared:
            w = counts[pidx].astype(np.float64)
            if w.sum() <= 0.0:
                continue
            for k, fn in metric_fns.items():
                ma = fn(y, pa, w)
                mb = fn(y, pb, w)
                if np.isfinite(ma) and np.isfinite(mb):
                    split_d[k].append(ma - mb)
        for k in metric_fns:
            boot_diffs[k][b] = float(np.mean(split_d[k])) if split_d[k] else np.nan

    results: dict[str, dict[str, float]] = {}
    for k in metric_fns:
        arr_a = np.asarray(obs_a[k], dtype=np.float64)
        arr_b = np.asarray(obs_b[k], dtype=np.float64)
        bd = boot_diffs[k]
        bd = bd[np.isfinite(bd)]
        f_le = float(np.mean(bd <= 0.0))
        f_ge = float(np.mean(bd >= 0.0))
        p_val = min(1.0, 2.0 * min(f_le, f_ge))
        results[k] = {
            "mean_a": float(np.mean(arr_a)),
            "sd_a": float(np.std(arr_a, ddof=0)),
            "mean_b": float(np.mean(arr_b)),
            "sd_b": float(np.std(arr_b, ddof=0)),
            "diff": float(np.mean(arr_a - arr_b)),
            "ci_low": float(np.percentile(bd, 2.5)),
            "ci_high": float(np.percentile(bd, 97.5)),
            "p_value": p_val,
            "n_papers": n_papers,
            "n_splits": len(splits),
            "n_boot": int(len(bd)),
        }
    return results


def load_paired_prediction_dirs(
    dir_a: Path,
    dir_b: Path,
    seeds: list[int] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Load and align `seed_<s>/test_predictions.csv` from two model run directories."""
    import pandas as pd

    if seeds is None:
        seeds = sorted(
            int(p.name.replace("seed_", ""))
            for p in dir_a.glob("seed_*")
            if (p / "test_predictions.csv").exists()
        )
    if not seeds:
        raise FileNotFoundError(f"No seed_*/test_predictions.csv files found in {dir_a}")

    splits: list[dict[str, np.ndarray]] = []
    for s in seeds:
        fa = dir_a / f"seed_{s}" / "test_predictions.csv"
        fb = dir_b / f"seed_{s}" / "test_predictions.csv"
        if not fa.exists() or not fb.exists():
            raise FileNotFoundError(f"Missing predictions for seed {s}: {fa} or {fb}")
        da = pd.read_csv(fa, dtype={"rid": str, "pmid": str})
        db = pd.read_csv(fb, dtype={"rid": str, "pmid": str})
        merged = da.merge(db[["rid", "yhat"]], on="rid", suffixes=("_a", "_b"))
        if len(merged) != len(da):
            raise ValueError(f"Seed {s}: rid alignment mismatch ({len(merged)} vs {len(da)})")
        splits.append({
            "pmid": merged["pmid"].astype(str).to_numpy(),
            "y": merged["y"].astype(np.float64).to_numpy(),
            "yhat_a": merged["yhat_a"].astype(np.float64).to_numpy(),
            "yhat_b": merged["yhat_b"].astype(np.float64).to_numpy(),
        })
    return splits


def format_p_value(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"
