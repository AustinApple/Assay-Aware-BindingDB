#!/usr/bin/env python3
"""Test-time paper-level protocol-shuffling negative control (Section 4.3, Table S10).

Evaluates trained `Full` checkpoints on each test split after randomly permuting
protocol tokens across distinct test papers (paper-level derangement: every test
paper receives the protocol of a strictly different test paper, preserving
within-paper protocol coherence while breaking molecule-to-protocol alignment).

Results are averaged across `n_perms` (default 20) independent paper-level
derangements per split and compared directly against unshuffled `Full` and `Mol.`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml

from evaluation.metrics import compute_all_metrics
from features.parse_numeric import TrainScaler
from models.assay_aware import AssayAwareModel


def random_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a uniform random derangement `perm` of `0..n-1` with `perm[i] != i`."""
    if n < 2:
        raise ValueError("Cannot form a derangement with fewer than 2 items")
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


def evaluate_batched(
    model: AssayAwareModel,
    g: np.ndarray,
    ep: np.ndarray,
    z: np.ndarray,
    nm: np.ndarray,
    text_idx: np.ndarray,
    text_vectors: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    mol_only: bool = False,
) -> np.ndarray:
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
                mol_only=mol_only,
            )
            preds[sl] = out.cpu().numpy()
    return preds


def run_shuffle_control(
    config_path: Path,
    data_dir: Path,
    splits_dir: Path,
    ckpt_dir: Path,
    seeds: list[int],
    n_perms: int = 20,
    batch_size: int = 256,
    device_str: str | None = None,
    out_json: Path | None = None,
) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assay = cfg["assay"]

    arr = np.load(data_dir / "arrays.npz", allow_pickle=True)
    text_vectors = np.load(data_dir / "text_vectors.npy")
    g_all = np.load(data_dir / "boltz2_g.npy").astype(np.float32)
    pmids_all = arr["pmid"].astype(str)
    y_all = arr["y"].astype(np.float32)
    ep_all = arr["endpoint_id"].astype(np.int64)
    raw_num_all = arr["raw_numeric"]
    text_idx_all = arr["text_idx"].astype(np.int32)

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    full_metrics: list[dict[str, float]] = []
    mol_metrics: list[dict[str, float]] = []
    shuf_metrics_by_perm: list[list[dict[str, float]]] = [[] for _ in range(n_perms)]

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

        yhat_full = evaluate_batched(model, g_te, ep_te, z_te, nm_te, tidx_te, text_vectors, device, batch_size, mol_only=False)
        yhat_mol = evaluate_batched(model, g_te, ep_te, z_te, nm_te, tidx_te, text_vectors, device, batch_size, mol_only=True)
        full_metrics.append(compute_all_metrics(y_te, yhat_full))
        mol_metrics.append(compute_all_metrics(y_te, yhat_mol))

        # Group test records by paper (PMID) and pick one representative row per paper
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
                # Sample donor protocol rows from the target donor paper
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
                mol_only=False,
            )
            shuf_metrics_by_perm[p_idx].append(compute_all_metrics(y_te, yhat_shuf))

    def _agg(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
        return {
            k: {"mean": float(np.mean([r[k] for r in rows])), "sd": float(np.std([r[k] for r in rows]))}
            for k in ("mse", "rp", "cindex")
        }

    # Average across permutations: mean of split means, mean of across-split SDs
    shuf_summary = {}
    for k in ("mse", "rp", "cindex"):
        perm_means = [float(np.mean([r[k] for r in pm])) for pm in shuf_metrics_by_perm]
        perm_sds = [float(np.std([r[k] for r in pm])) for pm in shuf_metrics_by_perm]
        shuf_summary[k] = {
            "mean": float(np.mean(perm_means)),
            "mean_split_sd": float(np.mean(perm_sds)),
            "perm_sd": float(np.std(perm_means)),
        }

    summary = {
        "assay": assay,
        "seeds": seeds,
        "n_perms": n_perms,
        "full": _agg(full_metrics),
        "full_mol_masked": _agg(mol_metrics),
        "full_shuffled": shuf_summary,
    }

    print(f"\n=== Paper-Level Protocol-Shuffling Negative Control ({assay.upper()}, {len(seeds)} splits, {n_perms} perms) ===")
    for label, block in [
        ("Full", summary["full"]),
        ("Full (masked)", summary["full_mol_masked"]),
        ("Full (shuffled)", summary["full_shuffled"]),
    ]:
        sd_key = "mean_split_sd" if "mean_split_sd" in block["mse"] else "sd"
        print(
            f"{label:16s} | "
            f"MSE: {block['mse']['mean']:.3f} ± {block['mse'][sd_key]:.3f} | "
            f"Rp: {block['rp']['mean']:.3f} ± {block['rp'][sd_key]:.3f} | "
            f"c-index: {block['cindex']['mean']:.3f} ± {block['cindex'][sd_key]:.3f}"
        )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--n-perms", type=int, default=20)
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
        n_perms=args.n_perms,
        batch_size=args.batch_size,
        device_str=args.device,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
