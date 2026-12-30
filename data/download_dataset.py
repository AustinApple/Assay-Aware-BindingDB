#!/usr/bin/env python3
"""Download Assay-Aware BindingDB from Hugging Face Hub.

Repository: https://huggingface.co/datasets/AustinApple/Assay-Aware-BindingDB

Each JSONL file contains verified, standardized structured protocol annotations
indexed by BindingDB `reactant_set_id` and `pmid`.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "AustinApple/Assay-Aware-BindingDB"
ALL_ASSAYS = ("itc", "spr", "rba", "fpa")


def download_assays(
    out_dir: Path,
    assays: tuple[str, ...] = ALL_ASSAYS,
    repo_id: str = REPO_ID,
    revision: str | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for assay in assays:
        assay = assay.lower()
        if assay not in ALL_ASSAYS:
            raise ValueError(f"Unknown assay '{assay}'; expected one of {ALL_ASSAYS}")
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=f"data/{assay}.jsonl",
            repo_type="dataset",
            revision=revision,
        )
        dst = out_dir / f"{assay}.jsonl"
        shutil.copy2(cached, dst)
        n_lines = sum(1 for _ in dst.open("r", encoding="utf-8"))
        print(f"[download] {assay.upper():3s} -> {dst} ({n_lines:,} records)")
        saved.append(dst)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--assays", nargs="+", default=list(ALL_ASSAYS), choices=ALL_ASSAYS)
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--revision", default=None, help="Optional git commit/tag on HF Hub")
    args = ap.parse_args()
    download_assays(args.out_dir, tuple(args.assays), repo_id=args.repo_id, revision=args.revision)


if __name__ == "__main__":
    main()
