#!/usr/bin/env python3
"""Aggregate multi-seed predictions and run paired PMID-cluster bootstrap tests."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from evaluation.bootstrap import format_p_value, load_paired_prediction_dirs, paired_pmid_bootstrap
from evaluation.metrics import compute_all_metrics


def summarize_single(pred_dir: Path, seeds: list[int] | None = None) -> dict[str, dict[str, float]]:
    if seeds is None:
        seeds = sorted(
            int(p.name.replace("seed_", ""))
            for p in pred_dir.glob("seed_*")
            if (p / "test_predictions.csv").exists()
        )
    rows = []
    for s in seeds:
        df = pd.read_csv(pred_dir / f"seed_{s}" / "test_predictions.csv")
        rows.append(compute_all_metrics(df["y"].to_numpy(), df["yhat"].to_numpy()))
    return {
        k: {
            "mean": float(np.mean([r[k] for r in rows])),
            "sd": float(np.std([r[k] for r in rows], ddof=0)),
            "n_splits": len(rows),
        }
        for k in ("mse", "rp", "cindex")
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds-a", type=Path, required=True, help="Directory with seed_*/test_predictions.csv (Model A)")
    ap.add_argument("--preds-b", type=Path, default=None, help="Optional comparison Model B directory for paired bootstrap")
    ap.add_argument("--name-a", default="Model A")
    ap.add_argument("--name-b", default="Model B")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.preds_b is None:
        res = summarize_single(args.preds_a, args.seeds)
        print(f"\n=== {args.name_a} ({res['mse']['n_splits']} splits) ===")
        print(
            f"MSE: {res['mse']['mean']:.3f} ± {res['mse']['sd']:.3f} | "
            f"Rp: {res['rp']['mean']:.3f} ± {res['rp']['sd']:.3f} | "
            f"c-index: {res['cindex']['mean']:.3f} ± {res['cindex']['sd']:.3f}"
        )
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    splits = load_paired_prediction_dirs(args.preds_a, args.preds_b, args.seeds)
    boot = paired_pmid_bootstrap(splits, n_boot=args.n_boot, seed=args.seed)

    print(
        f"\n=== Paired PMID-Cluster Bootstrap: {args.name_a} vs. {args.name_b} "
        f"({boot['mse']['n_splits']} splits, {boot['mse']['n_papers']} distinct PMIDs, N_b={args.n_boot}) ==="
    )
    print(f"{'Metric':8s} | {args.name_a:17s} | {args.name_b:17s} | {'Diff (A-B)':10s} | {'95% CI':18s} | p-value")
    print("-" * 88)
    for k, label in [("mse", "MSE"), ("rp", "Rp"), ("cindex", "c-index")]:
        r = boot[k]
        print(
            f"{label:8s} | "
            f"{r['mean_a']:.3f} ± {r['sd_a']:.3f}     | "
            f"{r['mean_b']:.3f} ± {r['sd_b']:.3f}     | "
            f"{r['diff']:+10.4f} | "
            f"[{r['ci_low']:+7.4f}, {r['ci_high']:+7.4f}] | "
            f"{format_p_value(r['p_value'])}"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(boot, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
