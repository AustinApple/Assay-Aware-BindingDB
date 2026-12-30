#!/usr/bin/env python3
"""Run inference with a trained Assay-Aware BindingDB checkpoint (`full`, `mol`, or `prot`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from evaluation.metrics import compute_all_metrics
from features.parse_numeric import TrainScaler
from models.assay_aware import AssayAwareModel
from models.protocol_baseline import ProtocolBaseline
from train import load_dataset_bundle, predict_assay_aware, predict_protocol_baseline


def run_predict(
    config_path: Path,
    checkpoint_dir: Path,
    data_dir: Path,
    out_csv: Path,
    split_npz: Path | None = None,
    split_name: str = "test",
    batch_size: int = 256,
    device_str: str | None = None,
) -> pd.DataFrame:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(checkpoint_dir / "best.pt", map_location=device, weights_only=True)
    variant = ckpt["variant"]

    data = load_dataset_bundle(data_dir, need_boltz2=(variant != "prot"))
    if split_npz is not None:
        idx = np.load(split_npz)[split_name]
    else:
        idx = np.arange(len(data["rid"]), dtype=np.int64)

    if variant == "prot":
        model = ProtocolBaseline.from_config(cfg, text_dim=int(ckpt["text_dim"])).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        yhat = predict_protocol_baseline(
            model,
            data["whole_text_idx"][idx],
            data["endpoint_id"][idx],
            data["text_vectors"],
            device,
            batch_size=batch_size,
        )
    else:
        scaler = TrainScaler.from_dict(json.loads((checkpoint_dir / "normalizer.json").read_text(encoding="utf-8")))
        z, nm = scaler.transform(data["raw_numeric"][idx])
        model = AssayAwareModel.from_config(
            cfg,
            n_numeric=int(ckpt["n_numeric"]),
            n_text=int(ckpt["n_text"]),
            g_dim=int(ckpt["g_dim"]),
            text_dim=int(ckpt["text_dim"]),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        yhat = predict_assay_aware(
            model,
            data["g"][idx],
            data["endpoint_id"][idx],
            z,
            nm,
            data["text_idx"][idx],
            data["text_vectors"],
            device,
            batch_size=batch_size,
            mol_only=(variant == "mol"),
        )

    out_df = pd.DataFrame({
        "rid": data["rid"][idx],
        "pmid": data["pmid"][idx],
        "y": data["y"][idx],
        "yhat": yhat,
    })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    if np.all(np.isfinite(out_df["y"].to_numpy())):
        m = compute_all_metrics(out_df["y"].to_numpy(), out_df["yhat"].to_numpy())
        print(
            f"[predict] {variant} ({len(out_df):,} rows) -> "
            f"MSE={m['mse']:.4f}, Rp={m['rp']:.4f}, c-index={m['cindex']:.4f} | saved {out_csv}"
        )
    else:
        print(f"[predict] {variant} ({len(out_df):,} rows) -> saved {out_csv}")
    return out_df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint-dir", type=Path, required=True, help="Directory containing best.pt (and normalizer.json)")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--split-npz", type=Path, default=None, help="Optional split .npz file to subset rows")
    ap.add_argument("--split-name", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    run_predict(
        config_path=args.config,
        checkpoint_dir=args.checkpoint_dir,
        data_dir=args.data_dir,
        out_csv=args.out_csv,
        split_npz=args.split_npz,
        split_name=args.split_name,
        batch_size=args.batch_size,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
