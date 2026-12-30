#!/usr/bin/env python3
"""Preprocess Assay-Aware BindingDB cohorts and generate leakage-aware splits.

Filtering rules (Section 4.2):
  - Exclude entries with null `structured_description`.
  - Exclude censored affinities (`>` or `<` relations) and non-positive values.
  - Validate ligand SMILES with RDKit (when installed) and require non-empty sequence.
  - Compute p-affinity = 9 - log10(value_nM) = -log10(value_M).

Splitting strategies:
  - `paper_protein` (default, main benchmark): groups papers linked through shared
    exact protein sequences into indivisible connected components and greedily assigns
    components (largest first, deterministic random tie-breaking per seed) to whichever
    partition (train/valid/test; target 70/10/20 by unique paper count) is furthest
    below its target paper count. Guarantees 0 paper overlap and 0 exact-sequence overlap.
  - `paper`: disjoint by PMID only (70/10/20 by unique paper count).
  - `random`: record-level random split (70/10/20).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ENDPOINT_TO_ID = {"Kd": 0, "Ki": 1, "IC50": 2}


def canonical_smiles(smi: str) -> str | None:
    if not smi or not smi.strip():
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except ImportError:
        return smi.strip()


def murcko_scaffold(smi: str) -> str:
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return ""
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return ""


def seq_hash(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()


def build_cohort(records_path: Path, out_csv: Path) -> pd.DataFrame:
    rows = []
    with records_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("structured_description") is None:
                continue
            aff = r.get("affinity_data")
            if not isinstance(aff, dict):
                continue
            if aff.get("relation", "=") != "=":
                continue
            val = aff.get("value")
            if val is None or float(val) <= 0:
                continue
            ep = aff.get("type")
            if ep not in ENDPOINT_TO_ID:
                continue
            seq = (r.get("sequence") or "").strip()
            smi = canonical_smiles(((r.get("ligand") or {}).get("smiles")) or "")
            if not seq or not smi:
                continue
            unit = (aff.get("unit") or "nM").strip()
            scale_to_m = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "µM": 1e-6, "μM": 1e-6, "nM": 1e-9, "pM": 1e-12}.get(unit, 1e-9)
            y = -math.log10(float(val) * scale_to_m)
            rows.append({
                "rid": str(int(r["reactant_set_id"])),
                "pmid": str(int(r["pmid"])),
                "endpoint": ep,
                "endpoint_id": ENDPOINT_TO_ID[ep],
                "y": y,
                "censor": 0,
                "protein_group": seq_hash(seq),
                "scaffold_group": murcko_scaffold(smi),
                "smiles": smi,
            })

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def _connected_paper_components(pmids: np.ndarray, proteins: np.ndarray) -> list[list[str]]:
    """Build connected components of PMIDs linked by sharing an exact protein sequence."""
    paper_to_prots: dict[str, set[str]] = defaultdict(set)
    prot_to_papers: dict[str, set[str]] = defaultdict(set)
    for p, g in zip(pmids, proteins):
        paper_to_prots[p].add(g)
        prot_to_papers[g].add(p)

    visited: set[str] = set()
    components: list[list[str]] = []
    for p in sorted(paper_to_prots):
        if p in visited:
            continue
        comp: list[str] = []
        stack = [p]
        visited.add(p)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for g in paper_to_prots[cur]:
                for nb in prot_to_papers[g]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        components.append(sorted(comp))
    return components


def make_paper_protein_split(
    df: pd.DataFrame,
    seed: int,
    ratios: tuple[float, float, float] = (0.70, 0.10, 0.20),
) -> dict[str, np.ndarray]:
    """Assign connected paper-protein components (largest first) to the partition
    with the largest remaining paper-count deficit (test wins ties before valid)."""
    pmids = df["pmid"].astype(str).to_numpy()
    prots = df["protein_group"].astype(str).to_numpy()
    comps = _connected_paper_components(pmids, prots)

    rng = np.random.RandomState(seed)
    order = rng.permutation(len(comps))
    # Sort descending by component paper count, with random tie-breaking via `order`
    ranked = sorted(range(len(comps)), key=lambda i: (-len(comps[i]), order[i]))

    total_papers = sum(len(c) for c in comps)
    targets = {
        "train": ratios[0] * total_papers,
        "valid": ratios[1] * total_papers,
        "test": ratios[2] * total_papers,
    }
    counts = {"train": 0, "valid": 0, "test": 0}
    priority = {"train": 0, "test": 1, "valid": 2}
    paper_split: dict[str, str] = {}

    for idx in ranked:
        comp = comps[idx]
        best = max(("train", "test", "valid"), key=lambda part: (targets[part] - counts[part], -priority[part]))
        counts[best] += len(comp)
        for p in comp:
            paper_split[p] = best

    splits = {
        part: np.array([i for i, p in enumerate(pmids) if paper_split[p] == part], dtype=np.int64)
        for part in ("train", "valid", "test")
    }
    # Assert strict paper and exact-sequence disjointness
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        assert not (set(pmids[splits[a]]) & set(pmids[splits[b]])), f"PMID leakage between {a}/{b}"
        assert not (set(prots[splits[a]]) & set(prots[splits[b]])), f"Protein leakage between {a}/{b}"
    return splits


def make_paper_split(df: pd.DataFrame, seed: int, ratios=(0.70, 0.10, 0.20)) -> dict[str, np.ndarray]:
    pmids = df["pmid"].astype(str).to_numpy()
    uniq = sorted(set(pmids))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(uniq)
    n_test = int(ratios[2] * len(uniq))
    n_val = int(ratios[1] * len(uniq))
    test_p = set(perm[:n_test])
    val_p = set(perm[n_test : n_test + n_val])
    return {
        "test": np.array([i for i, p in enumerate(pmids) if p in test_p], dtype=np.int64),
        "valid": np.array([i for i, p in enumerate(pmids) if p in val_p], dtype=np.int64),
        "train": np.array([i for i, p in enumerate(pmids) if p not in test_p and p not in val_p], dtype=np.int64),
    }


def make_random_split(df: pd.DataFrame, seed: int, ratios=(0.70, 0.10, 0.20)) -> dict[str, np.ndarray]:
    n = len(df)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_test = int(ratios[2] * n)
    n_val = int(ratios[1] * n)
    return {
        "test": np.sort(perm[:n_test]).astype(np.int64),
        "valid": np.sort(perm[n_test : n_test + n_val]).astype(np.int64),
        "train": np.sort(perm[n_test + n_val :]).astype(np.int64),
    }


def run_preprocess(
    input_dir: Path,
    out_dir: Path,
    splits_dir: Path,
    assays: Iterable[str],
    seeds: Iterable[int],
    strategy: str = "paper_protein",
) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    for assay in assays:
        rec_path = input_dir / f"{assay}.jsonl"
        if not rec_path.exists():
            print(f"[preprocess] Skipping {assay}: {rec_path} not found")
            continue
        cohort_csv = out_dir / assay / "cohort.csv"
        df = build_cohort(rec_path, cohort_csv)
        print(f"[preprocess] {assay.upper():3s}: {len(df):,} eligible modeling rows ({df['pmid'].nunique():,} PMIDs, {df['protein_group'].nunique():,} sequences)")
        for s in seeds:
            if strategy == "paper_protein":
                sp = make_paper_protein_split(df, seed=s)
            elif strategy == "paper":
                sp = make_paper_split(df, seed=s)
            elif strategy == "random":
                sp = make_random_split(df, seed=s)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            suffix = "" if strategy == "paper_protein" else f"_{strategy}"
            np.savez(splits_dir / f"{assay}{suffix}_seed{s}.npz", **sp)
        s0 = np.load(splits_dir / f"{assay}{'' if strategy == 'paper_protein' else '_' + strategy}_seed0.npz")
        print(f"             seed 0 sizes: train={len(s0['train']):,}, valid={len(s0['valid']):,}, test={len(s0['test']):,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--assays", nargs="+", default=["itc", "spr", "rba", "fpa"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--strategy", choices=["paper_protein", "paper", "random"], default="paper_protein")
    args = ap.parse_args()
    run_preprocess(args.input_dir, args.out_dir, args.splits_dir, args.assays, args.seeds, args.strategy)


if __name__ == "__main__":
    main()
