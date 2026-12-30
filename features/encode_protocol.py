#!/usr/bin/env python3
"""Redact, parse numeric protocol fields, and encode protocol text embeddings.

Produces a compact, reproducible feature bundle aligned row-for-row with `cohort.csv`:
  - `arrays.npz`: `rid`, `pmid`, `y`, `endpoint_id`, `raw_numeric`, `text_idx`, `whole_text_idx`
  - `text_vectors.npy`: `[U, D]` float32 unit-normalized embeddings (row 0 = zeros for missing)
  - `texts.json`: list of `U` deduplicated text strings (`texts[0] == ""`)
  - `feature_schema.json`: numeric slot specs, text field names, and redaction metadata

By default, unique strings are encoded with `Qwen/Qwen3-Embedding-8B` (4096-d, L2-normalized)
via `sentence-transformers`. Pass `--mock-embeddings` for fast deterministic CPU testing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from features.parse_numeric import extract_numeric_matrix
from features.redact import extract_text_field, load_redacted_fields


def encode_texts_qwen3(
    unique_texts: list[str],
    model_name: str = "Qwen/Qwen3-Embedding-8B",
    batch_size: int = 32,
    device: str | None = None,
) -> np.ndarray:
    """Encode deduplicated protocol strings into unit-normalized float32 embeddings.

    Row 0 (`""`) is reserved as an exact zero vector for missing fields.
    """
    import torch
    from sentence_transformers import SentenceTransformer

    model_kwargs = {"torch_dtype": torch.bfloat16}
    tokenizer_kwargs = {"padding_side": "left"}
    model = SentenceTransformer(
        model_name,
        device=device,
        model_kwargs=model_kwargs,
        tokenizer_kwargs=tokenizer_kwargs,
        trust_remote_code=True,
    )
    dim = model.get_sentence_embedding_dimension()
    out = np.zeros((len(unique_texts), dim), dtype=np.float32)
    if len(unique_texts) > 1:
        vecs = model.encode(
            unique_texts[1:],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        out[1:] = vecs.astype(np.float32)
    return out


def encode_texts_mock(unique_texts: list[str], dim: int = 4096) -> np.ndarray:
    """Deterministic unit-normalized mock embeddings for CPU testing without GPU weights."""
    out = np.zeros((len(unique_texts), dim), dtype=np.float32)
    for i, s in enumerate(unique_texts[1:], start=1):
        seed = int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "little") % (2**32)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(dim).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        out[i] = v
    return out


def load_records_by_rid(records_path: Path) -> dict[str, dict[str, Any]]:
    by_rid: dict[str, dict[str, Any]] = {}
    with records_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(int(r["reactant_set_id"]))
            by_rid[rid] = r
    return by_rid


def build_protocol_features(
    config_path: Path,
    cohort_csv: Path,
    records_jsonl: Path,
    out_dir: Path,
    redact: bool = True,
    oneliner_mode: bool = False,
    model_name: str = "Qwen/Qwen3-Embedding-8B",
    batch_size: int = 32,
    device: str | None = None,
    mock_embeddings: bool = False,
    mock_dim: int = 4096,
) -> None:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cohort = pd.read_csv(cohort_csv, dtype={"rid": str, "pmid": str})
    records_by_rid = load_records_by_rid(records_jsonl)

    descriptions: list[dict[str, Any] | None] = []
    raw_records: list[dict[str, Any]] = []
    for rid in cohort["rid"]:
        rec = records_by_rid.get(str(rid))
        if rec is None:
            raise KeyError(f"reactant_set_id={rid} present in {cohort_csv} but missing from {records_jsonl}")
        raw_records.append(rec)
        descriptions.append(rec.get("structured_description"))

    redacted_paths = load_redacted_fields(cfg) if redact else set()
    numeric_specs = cfg.get("numeric_fields", [])
    text_fields = cfg.get("text_fields", ["__whole_description__"])

    if oneliner_mode:
        # One-liner baseline (Table S11): only BindingDB's assay_description text token
        raw_numeric = np.full((len(cohort), 2 * len(numeric_specs)), np.nan, dtype=np.float64)
        _, slot_names, slot_specs = extract_numeric_matrix([], numeric_specs, redacted_paths)
        text_fields = ["__whole_description__"]
    else:
        raw_numeric, slot_names, slot_specs = extract_numeric_matrix(
            descriptions, numeric_specs, redacted_paths=redacted_paths
        )

    # Deduplicate all text strings; index 0 is reserved for missing ("")
    text_to_id: dict[str, int] = {"": 0}
    unique_texts: list[str] = [""]
    text_idx = np.zeros((len(cohort), len(text_fields)), dtype=np.int32)

    for i, (rec, desc) in enumerate(zip(raw_records, descriptions)):
        for t_j, field_name in enumerate(text_fields):
            if oneliner_mode:
                s = str(rec.get("assay_description") or "").strip()
            else:
                s = extract_text_field(desc, field_name, redacted_paths=redacted_paths)
            if not s:
                text_idx[i, t_j] = 0
                continue
            tid = text_to_id.get(s)
            if tid is None:
                tid = len(unique_texts)
                text_to_id[s] = tid
                unique_texts.append(s)
            text_idx[i, t_j] = tid

    whole_col = text_fields.index("__whole_description__") if "__whole_description__" in text_fields else len(text_fields) - 1
    whole_text_idx = text_idx[:, whole_col].copy()

    print(
        f"[encode_protocol] {cfg['assay'].upper()}: {len(cohort):,} records | "
        f"{raw_numeric.shape[1]} numeric slots | {len(text_fields)} text tokens | "
        f"{len(unique_texts) - 1:,} unique non-empty strings (redact={redact})"
    )

    if mock_embeddings:
        vectors = encode_texts_mock(unique_texts, dim=mock_dim)
    else:
        vectors = encode_texts_qwen3(unique_texts, model_name=model_name, batch_size=batch_size, device=device)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "arrays.npz",
        rid=cohort["rid"].astype(str).to_numpy(),
        pmid=cohort["pmid"].astype(str).to_numpy(),
        y=cohort["y"].astype(np.float32).to_numpy(),
        endpoint_id=cohort["endpoint_id"].astype(np.int64).to_numpy(),
        raw_numeric=raw_numeric,
        text_idx=text_idx,
        whole_text_idx=whole_text_idx,
    )
    np.save(out_dir / "text_vectors.npy", vectors)
    (out_dir / "texts.json").write_text(json.dumps(unique_texts, ensure_ascii=False), encoding="utf-8")
    schema_meta = {
        "assay": cfg["assay"],
        "redact": redact,
        "oneliner_mode": oneliner_mode,
        "embedding_model": "mock" if mock_embeddings else model_name,
        "text_dim": int(vectors.shape[1]),
        "text_fields": text_fields,
        "numeric_slot_names": slot_names,
        "numeric_slot_specs": slot_specs,
        "redacted_fields": sorted(redacted_paths),
    }
    (out_dir / "feature_schema.json").write_text(json.dumps(schema_meta, indent=2), encoding="utf-8")
    print(f"[encode_protocol] Saved feature bundle to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--cohort", type=Path, required=True)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--redact", action="store_true", default=True, help="Apply Table S6 field redaction (default)")
    ap.add_argument("--no-redact", dest="redact", action="store_false", help="Disable field redaction (ablation)")
    ap.add_argument("--oneliner", action="store_true", help="Use BindingDB one-liner assay_description only")
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--mock-embeddings", action="store_true", help="Use deterministic hashed unit vectors (CPU test)")
    ap.add_argument("--mock-dim", type=int, default=4096)
    args = ap.parse_args()

    build_protocol_features(
        config_path=args.config,
        cohort_csv=args.cohort,
        records_jsonl=args.records,
        out_dir=args.out_dir,
        redact=args.redact,
        oneliner_mode=args.oneliner,
        model_name=args.model,
        batch_size=args.batch_size,
        device=args.device,
        mock_embeddings=args.mock_embeddings,
        mock_dim=args.mock_dim,
    )


if __name__ == "__main__":
    main()
