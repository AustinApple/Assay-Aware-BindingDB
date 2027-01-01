#!/usr/bin/env python3
"""Test-time paper-level protocol-shuffling negative control (Section 4.3, Table S10).

Evaluates trained `Full` checkpoints on each test split after randomly permuting
protocol tokens across distinct test papers (paper-level derangement: every test
paper receives the protocol of a strictly different test paper, preserving
within-paper protocol coherence while breaking molecule-to-protocol alignment).

Results are averaged across `n_perms` (default 20) independent paper-level
derangements per split, compared against unshuffled `Full` and the independently
trained `Mol.` baseline (`--mol-preds-dir`), and tested via the paired PMID-cluster
bootstrap (Algorithm S1, `N_b = 2,000` resamples) to reproduce the reported
`p < 0.001` vs. Full comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from evaluation.bootstrap import format_p_value
from evaluation.metrics import compute_all_metrics, weighted_cindex, weighted_mse, weighted_pearson
from features.parse_numeric import TrainScaler


def random_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a uniform random derangement `perm` of `0..n-1` with `perm[i] != i`."""
    if n < 2:
        raise ValueError("Cannot form a derangement with fewer than 2 items")
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


def evaluate_batched(
    model,
    g: np.ndarray,
    ep: np.ndarray,
    z: np.ndarray,
    nm: np.ndarray,
    text_idx: np.ndarray,
    text_vectors: np.ndarray,
    device,
    batch_size: int = 256,
) -> np.ndarray:
    import torch

    model.eval()
    preds = np.empty(len(g), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(g), batch_size):
            sl = slice(start, start + batch_size)
            tidx = text_idx[sl]
            tvec = text_vectors[tidx]
            tm = tidx > 0
            out = model(
                g=torch.from_numpy(g[sl]).to(device),
                endpoint_id=torch.from_numpy(ep[sl]).to(device),
                z=torch.from_numpy(z[sl]).to(device),
                nm=torch.from_numpy(nm[sl]).to(device),
                text=torch.from_numpy(tvec).to(device),
                tm=torch.from_numpy(tm).to(device),
                token_dropout=0.0,
                mol_only=False,
            )
            preds[sl] = out.cpu().numpy()
    return preds


def paired_pmid_bootstrap_shuffled(
    splits_records: list[dict],
    ref_key: str,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Algorithm S1 paired PMID-cluster bootstrap comparing `Full (shuffled)` minus `ref_key`.

    On each multinomial paper-weight resample, computes the weighted metric difference
    averaged across all `n_perms` test-set paper derangements within each split, then
    averaged across all evaluation splits.
    """
    all_pmids = sorted({str(p) for sp in splits_records for p in sp["pmid"]})
    pmid_to_idx = {p: i for i, p in enumerate(all_pmids)}
    n_papers = len(all_pmids)

    prepared = []
    for sp in splits_records:
        y = np.asarray(sp["y"], dtype=np.float64)
        ref = np.asarray(sp[ref_key], dtype=np.float64)
        shufs = [np.asarray(p, dtype=np.float64) for p in sp["yhat_shuf_perms"]]
        pidx = np.array([pmid_to_idx[str(p)] for p in sp["pmid"]], dtype=np.int64)
        prepared.append((y, ref, shufs, pidx))

    metric_fns = {
        "mse": weighted_mse,
        "rp": weighted_pearson,
        "cindex": weighted_cindex,
    }

    # Observed unweighted mean difference (shuffled - ref)
    obs_diffs: dict[str, list[float]] = {k: [] for k in metric_fns}
    for y, ref, shufs, _ in prepared:
        for k, fn in metric_fns.items():
            m_ref = fn(y, ref, None)
            m_shuf = float(np.mean([fn(y, sh, None) for sh in shufs]))
            obs_diffs[k].append(m_shuf - m_ref)

    rng = np.random.default_rng(seed)
    probs = np.full(n_papers, 1.0 / n_papers, dtype=np.float64)
    boot_diffs: dict[str, np.ndarray] = {k: np.empty(n_boot, dtype=np.float64) for k in metric_fns}

    for b in range(n_boot):
        counts = rng.multinomial(n_papers, probs)
        split_d: dict[str, list[float]] = {k: [] for k in metric_fns}
        for y, ref, shufs, pidx in prepared:
            w = counts[pidx].astype(np.float64)
            if w.sum() <= 0.0:
                continue
            for k, fn in metric_fns.items():
                m_ref = fn(y, ref, w)
                m_shuf = float(np.mean([fn(y, sh, w) for sh in shufs]))
                if np.isfinite(m_ref) and np.isfinite(m_shuf):
                    split_d[k].append(m_shuf - m_ref)
        for k in metric_fns:
            boot_diffs[k][b] = float(np.mean(split_d[k])) if split_d[k] else np.nan

    results: dict[str, dict[str, float]] = {}
    for k in metric_fns:
        bd = boot_diffs[k]
        bd = bd[np.isfinite(bd)]
        f_le = float(np.mean(bd <= 0.0))
        f_ge = float(np.mean(bd >= 0.0))
        p_val = min(1.0, 2.0 * min(f_le, f_ge))
        results[k] = {
            "diff": float(np.mean(obs_diffs[k])),
            "ci_low": float(np.percentile(bd, 2.5)),
            "ci_high": float(np.percentile(bd, 97.5)),
            "p_value": p_val,
            "n_papers": n_papers,
            "n_splits": len(splits_records),
            "n_boot": int(len(bd)),
        }
    return results


def _load_mol_predictions(mol_preds_dir: Path, seed: int, rids: np.ndarray) -> np.ndarray:
    import pandas as pd

    csv_path = mol_preds_dir / f"seed_{seed}" / "test_predictions.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Independently trained Mol. predictions not found: {csv_path}")
    df = pd.read_csv(csv_path, dtype={"rid": str})
    by_rid = dict(zip(df["rid"].astype(str), df["yhat"].astype(np.float64)))
    missing = [str(r) for r in rids if str(r) not in by_rid]
    if missing:
        raise KeyError(f"Seed {seed}: {len(missing)} test rids missing from {csv_path} (first 3: {missing[:3]})")
    return np.array([by_rid[str(r)] for r in rids], dtype=np.float32)


def run_shuffle_control(
    config_path: Path,
    data_dir: Path,
    splits_dir: Path,
    ckpt_dir: Path,
    seeds: list[int],
    mol_preds_dir: Path | None = None,
    n_perms: int = 20,
    n_boot: int = 2000,
    boot_seed: int = 0,
    batch_size: int = 256,
    device_str: str | None = None,
    out_json: Path | None = None,
) -> dict:
    import torch
    import yaml
    from models.assay_aware import AssayAwareModel

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assay = cfg["assay"]

    arr = np.load(data_dir / "arrays.npz", allow_pickle=True)
    text_vectors = np.load(data_dir / "text_vectors.npy")
    g_all = np.load(data_dir / "boltz2_g.npy").astype(np.float32)
    rids_all = arr["rid"].astype(str)
    pmids_all = arr["pmid"].astype(str)
    y_all = arr["y"].astype(np.float32)
    ep_all = arr["endpoint_id"].astype(np.int64)
    raw_num_all = arr["raw_numeric"]
    text_idx_all = arr["text_idx"].astype(np.int32)

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    full_metrics: list[dict[str, float]] = []
    mol_metrics: list[dict[str, float]] = []
    shuf_metrics_by_perm: list[list[dict[str, float]]] = [[] for _ in range(n_perms)]
    splits_records: list[dict] = []

    for s in seeds:
        split_path = splits_dir / f"{assay}_seed{s}.npz"
        sp = np.load(split_path)
        te_idx = sp["test"]

        seed_dir = ckpt_dir / f"seed_{s}"
        scaler = TrainScaler.from_dict(json.loads((seed_dir / "normalizer.json").read_text(encoding="utf-8")))
        z_te, nm_te = scaler.transform(raw_num_all[te_idx])
        tidx_te = text_idx_all[te_idx]
        g_te = g_all[te_idx]
        ep_te = ep_all[te_idx]
        y_te = y_all[te_idx]
        rid_te = rids_all[te_idx]
        pmid_te = pmids_all[te_idx]

        model = AssayAwareModel.from_config(
            cfg,
            n_numeric=z_te.shape[1],
            n_text=tidx_te.shape[1],
            g_dim=g_te.shape[1],
            text_dim=text_vectors.shape[1],
        ).to(device)
        ckpt = torch.load(seed_dir / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

        yhat_full = evaluate_batched(model, g_te, ep_te, z_te, nm_te, tidx_te, text_vectors, device, batch_size)
        full_metrics.append(compute_all_metrics(y_te, yhat_full))

        split_rec: dict = {
            "seed": s,
            "pmid": pmid_te,
            "y": y_te,
            "yhat_full": yhat_full,
            "yhat_shuf_perms": [],
        }

        if mol_preds_dir is not None:
            yhat_mol = _load_mol_predictions(mol_preds_dir, s, rid_te)
            mol_metrics.append(compute_all_metrics(y_te, yhat_mol))
            split_rec["yhat_mol"] = yhat_mol

        # Group test records by paper (PMID) and apply paper-level derangements
        uniq_pmids = sorted(set(pmid_te.tolist()))
        paper_rows = {p: np.where(pmid_te == p)[0] for p in uniq_pmids}
        rng = np.random.default_rng(10_000 + s)

        for p_idx in range(n_perms):
            perm = random_derangement(len(uniq_pmids), rng)
            donor_row_for_record = np.empty(len(te_idx), dtype=np.int64)
            for i_p, src_pmid in enumerate(uniq_pmids):
                dst_pmid = uniq_pmids[perm[i_p]]
                donor_rows = paper_rows[dst_pmid]
                target_rows = paper_rows[src_pmid]
                chosen = donor_rows[rng.integers(0, len(donor_rows), size=len(target_rows))]
                donor_row_for_record[target_rows] = chosen

            yhat_shuf = evaluate_batched(
                model,
                g_te,
                ep_te,
                z_te[donor_row_for_record],
                nm_te[donor_row_for_record],
                tidx_te[donor_row_for_record],
                text_vectors,
                device,
                batch_size,
            )
            shuf_metrics_by_perm[p_idx].append(compute_all_metrics(y_te, yhat_shuf))
            split_rec["yhat_shuf_perms"].append(yhat_shuf)

        splits_records.append(split_rec)

    def _agg(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
        return {
            k: {"mean": float(np.mean([r[k] for r in rows])), "sd": float(np.std([r[k] for r in rows], ddof=1 if len(rows) > 1 else 0))}
            for k in ("mse", "rp", "cindex")
        }

    # Average across permutations: mean of split means, mean of across-split SDs
    shuf_summary = {}
    for k in ("mse", "rp", "cindex"):
        perm_means = [float(np.mean([r[k] for r in pm])) for pm in shuf_metrics_by_perm]
        perm_sds = [float(np.std([r[k] for r in pm], ddof=1 if len(pm) > 1 else 0)) for pm in shuf_metrics_by_perm]
        shuf_summary[k] = {
            "mean": float(np.mean(perm_means)),
            "mean_split_sd": float(np.mean(perm_sds)),
            "perm_sd": float(np.std(perm_means)),
        }

    # Paired PMID-cluster bootstrap (Algorithm S1): Full (shuffled) vs. Full (and vs. Mol. if provided)
    boot_vs_full = paired_pmid_bootstrap_shuffled(splits_records, ref_key="yhat_full", n_boot=n_boot, seed=boot_seed)
    boot_vs_mol = (
        paired_pmid_bootstrap_shuffled(splits_records, ref_key="yhat_mol", n_boot=n_boot, seed=boot_seed)
        if mol_preds_dir is not None
        else None
    )

    summary: dict = {
        "assay": assay,
        "seeds": seeds,
        "n_perms": n_perms,
        "n_boot": n_boot,
        "full": _agg(full_metrics),
        "full_shuffled": shuf_summary,
        "bootstrap_shuffled_vs_full": boot_vs_full,
    }
    if mol_metrics:
        summary["mol"] = _agg(mol_metrics)
        summary["bootstrap_shuffled_vs_mol"] = boot_vs_mol

    print(f"\n=== Paper-Level Protocol-Shuffling Negative Control ({assay.upper()}, {len(seeds)} splits, {n_perms} perms) ===")
    rows_to_print = []
    if "mol" in summary:
        rows_to_print.append(("Mol.", summary["mol"]))
    rows_to_print.append(("Full", summary["full"]))
    rows_to_print.append(("Full (shuffled)", summary["full_shuffled"]))

    for label, block in rows_to_print:
        sd_key = "mean_split_sd" if "mean_split_sd" in block["mse"] else "sd"
        print(
            f"{label:16s} | "
            f"MSE: {block['mse']['mean']:.3f} ± {block['mse'][sd_key]:.3f} | "
            f"Rp: {block['rp']['mean']:.3f} ± {block['rp'][sd_key]:.3f} | "
            f"c-index: {block['cindex']['mean']:.3f} ± {block['cindex'][sd_key]:.3f}"
        )

    print(f"\nPaired PMID-cluster bootstrap (N_b={n_boot}): Full (shuffled) vs. Full")
    for k, name in (("mse", "MSE"), ("rp", "Rp"), ("cindex", "c-index")):
        r = boot_vs_full[k]
        print(f"  {name:7s}: diff={r['diff']:+.4f} (95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]), p={format_p_value(r['p_value'])}")
    if boot_vs_mol is not None:
        print(f"Paired PMID-cluster bootstrap (N_b={n_boot}): Full (shuffled) vs. Mol.")
        for k, name in (("mse", "MSE"), ("rp", "Rp"), ("cindex", "c-index")):
            r = boot_vs_mol[k]
            print(f"  {name:7s}: diff={r['diff']:+.4f} (95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]), p={format_p_value(r['p_value'])}")

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Directory containing Full checkpoints (seed_*/best.pt)")
    ap.add_argument("--mol-preds-dir", type=Path, default=None, help="Optional independently trained Mol. directory (seed_*/test_predictions.csv)")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--n-perms", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    run_shuffle_control(
        config_path=args.config,
        data_dir=args.data_dir,
        splits_dir=args.splits_dir,
        ckpt_dir=args.ckpt_dir,
        seeds=args.seeds,
        mol_preds_dir=args.mol_preds_dir,
        n_perms=args.n_perms,
        n_boot=args.n_boot,
        boot_seed=args.boot_seed,
        batch_size=args.batch_size,
        device_str=args.device,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
