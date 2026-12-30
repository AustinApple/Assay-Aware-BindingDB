#!/usr/bin/env python3
"""Prepare Boltz-2 inputs and align frozen 128-d molecular complex embeddings `g`.

In the Assay-Aware BindingDB framework, each protein–ligand complex is represented by
the frozen 128-dimensional pair-pooled embedding `g` extracted from Boltz-2's affinity
prediction module (https://github.com/jwohlwend/boltz).

This script supports two workflows:
  1. `--mode prepare`: Writes one Boltz-2 YAML specification per record in `cohort.csv`
     (containing the target protein sequence and ligand SMILES with `affinity` enabled).
  2. `--mode collect`: Collects pre-extracted per-record `.npy` / `.npz` embeddings
     (keyed by `reactant_set_id`) into a single `boltz2_g.npy` matrix of shape `[N, 128]`
     aligned row-for-row with `cohort.csv`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def prepare_boltz2_inputs(cohort_csv: Path, records_jsonl: Path, yaml_dir: Path) -> None:
    """Write Boltz-2 YAML input files for every complex in `cohort.csv`."""
    cohort = pd.read_csv(cohort_csv, dtype={"rid": str})
    seq_by_rid: dict[str, str] = {}
    with records_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            seq_by_rid[str(int(r["reactant_set_id"]))] = (r.get("sequence") or "").strip()

    yaml_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for row in cohort.itertuples(index=False):
        rid = str(row.rid)
        seq = seq_by_rid.get(rid, "")
        smi = str(row.smiles).strip()
        if not seq or not smi:
            continue
        spec = {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": seq}},
                {"ligand": {"id": "B", "smiles": smi}},
            ],
            "properties": [{"affinity": {"binder": "B"}}],
        }
        (yaml_dir / f"rid_{rid}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        written += 1
    print(f"[extract_boltz2] Wrote {written:,} Boltz-2 YAML input files to {yaml_dir}")


def collect_embeddings(
    cohort_csv: Path,
    embed_dir: Path,
    out_npy: Path,
    dim: int = 128,
    key: str = "g",
) -> None:
    """Align per-record Boltz-2 `g` vectors (`rid_<id>.npy` or `.npz`) with `cohort.csv`."""
    cohort = pd.read_csv(cohort_csv, dtype={"rid": str})
    n = len(cohort)
    mat = np.zeros((n, dim), dtype=np.float32)
    missing: list[str] = []

    for i, rid in enumerate(cohort["rid"]):
        candidates = [
            embed_dir / f"rid_{rid}.npy",
            embed_dir / f"{rid}.npy",
            embed_dir / f"rid_{rid}.npz",
            embed_dir / f"{rid}.npz",
        ]
        found = next((p for p in candidates if p.exists()), None)
        if found is None:
            missing.append(str(rid))
            continue
        if found.suffix == ".npy":
            vec = np.load(found).astype(np.float32).reshape(-1)
        else:
            z = np.load(found)
            vec = z[key].astype(np.float32).reshape(-1)
        if vec.shape[0] != dim:
            raise ValueError(f"Expected {dim}-d vector for rid={rid}, got shape {vec.shape}")
        mat[i] = vec

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} / {n} Boltz-2 embeddings in {embed_dir} (first 5: {missing[:5]})"
        )

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, mat)
    print(f"[extract_boltz2] Saved aligned Boltz-2 embeddings {mat.shape} to {out_npy}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["prepare", "collect"], required=True)
    ap.add_argument("--cohort", type=Path, required=True)
    ap.add_argument("--records", type=Path, default=None, help="Required for --mode prepare")
    ap.add_argument("--yaml-dir", type=Path, default=Path("data/boltz2_inputs"))
    ap.add_argument("--embed-dir", type=Path, default=Path("data/boltz2_embeddings"))
    ap.add_argument("--out-npy", type=Path, default=Path("data/processed/boltz2_g.npy"))
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--npz-key", default="g")
    args = ap.parse_args()

    if args.mode == "prepare":
        if args.records is None:
            ap.error("--records is required when --mode prepare")
        prepare_boltz2_inputs(args.cohort, args.records, args.yaml_dir)
    else:
        collect_embeddings(args.cohort, args.embed_dir, args.out_npy, dim=args.dim, key=args.npz_key)


if __name__ == "__main__":
    main()
