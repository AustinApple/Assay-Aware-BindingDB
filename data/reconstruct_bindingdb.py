#!/usr/bin/env python3
"""Reconstruct complete Assay-Aware BindingDB records by joining with BindingDB (202601).

Joins the Hugging Face structured protocol release (`reactant_set_id`, `pmid`,
`structured_description`) with official BindingDB TSV tables:
  1. `BindingDB_All.tsv`: protein name, target sequence(s), ligand SMILES, and
     affinity measurements (Kd / Ki / IC50 in nM).
  2. `BindingDB_rsid_eaids.tsv` + `BindingDB_Assays.tsv` (optional): maps
     `Reactant_set_id` -> (Entry ID, Assay ID) -> BindingDB `DESCRIPTION`.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

ASSAY_ENDPOINTS = {
    "itc": ("Kd (nM)",),
    "spr": ("Kd (nM)",),
    "rba": ("Ki (nM)", "IC50 (nM)"),
    "fpa": ("Kd (nM)", "Ki (nM)", "IC50 (nM)"),
}
COL_TO_TYPE = {"Kd (nM)": "Kd", "Ki (nM)": "Ki", "IC50 (nM)": "IC50"}
AFF_RE = re.compile(r"^\s*([<>]=?|=)?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*$")


def parse_affinity_cell(raw: str) -> dict[str, Any] | None:
    if not raw or not raw.strip():
        return None
    m = AFF_RE.match(raw)
    if not m:
        return None
    rel = m.group(1) or "="
    val = float(m.group(2))
    return {"relation": rel, "value": val, "unit": "nM"}


def load_assay_descriptions(rsid_eaids_tsv: Path, assays_tsv: Path, target_rids: set[int]) -> dict[int, str]:
    """Map Reactant_set_id -> BindingDB assay DESCRIPTION via Entry ID and Assay ID."""
    rid_to_ea: dict[int, tuple[str, str]] = {}
    with rsid_eaids_tsv.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rsid_raw = row.get("Reactant_set_id") or row.get("reactant_set_id")
            if not rsid_raw:
                continue
            try:
                rid = int(rsid_raw)
            except ValueError:
                continue
            if rid in target_rids:
                eid = (row.get("Entry ID") or row.get("entryid") or "").strip()
                aid = (row.get("Assay ID") or row.get("assayid") or "").strip()
                rid_to_ea[rid] = (eid, aid)

    needed_ea = set(rid_to_ea.values())
    ea_to_desc: dict[tuple[str, str], str] = {}
    with assays_tsv.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            eid = (row.get("Entry ID") or row.get("entryid") or "").strip()
            aid = (row.get("Assay ID") or row.get("assayid") or "").strip()
            if (eid, aid) in needed_ea:
                ea_to_desc[(eid, aid)] = (row.get("Description") or row.get("DESCRIPTION") or "").strip()

    return {rid: ea_to_desc.get(ea, "") for rid, ea in rid_to_ea.items()}


def load_bindingdb_rows(bindingdb_tsv: Path, target_rids: set[int]) -> dict[int, dict[str, Any]]:
    """Stream BindingDB_All.tsv and retain only rows matching target reactant_set_ids."""
    found: dict[int, dict[str, Any]] = {}
    with bindingdb_tsv.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rsid_raw = row.get("BindingDB Reactant_set_id") or row.get("Reactant_set_id")
            if not rsid_raw:
                continue
            try:
                rid = int(rsid_raw)
            except ValueError:
                continue
            if rid not in target_rids:
                continue
            seqs = [
                (row.get(f"BindingDB Target Chain Sequence {i}") or "").strip()
                for i in range(1, 5)
            ]
            seqs = [s for s in seqs if s]
            found[rid] = {
                "protein": (row.get("Target Name") or "").strip(),
                "sequence": "|".join(seqs),
                "smiles": (row.get("Ligand SMILES") or "").strip(),
                "Kd (nM)": row.get("Kd (nM)", ""),
                "Ki (nM)": row.get("Ki (nM)", ""),
                "IC50 (nM)": row.get("IC50 (nM)", ""),
                "uniprot": (row.get("UniProt (SwissProt) Primary ID of Target Chain 1") or "").strip(),
            }
    return found


def reconstruct(
    hf_dir: Path,
    bindingdb_tsv: Path,
    out_dir: Path,
    rsid_eaids_tsv: Path | None = None,
    assays_tsv: Path | None = None,
    assays: tuple[str, ...] = ("itc", "spr", "rba", "fpa"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_records: dict[str, list[dict[str, Any]]] = {}
    all_rids: set[int] = set()
    for assay in assays:
        path = hf_dir / f"{assay}.jsonl"
        if not path.exists():
            continue
        recs = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
        hf_records[assay] = recs
        all_rids.update(int(r["reactant_set_id"]) for r in recs)

    print(f"[reconstruct] Loading BindingDB metadata for {len(all_rids):,} reactant_set_ids...")
    bdb = load_bindingdb_rows(bindingdb_tsv, all_rids)
    descs: dict[int, str] = {}
    if rsid_eaids_tsv and assays_tsv:
        print("[reconstruct] Joining BindingDB_rsid_eaids.tsv and BindingDB_Assays.tsv...")
        descs = load_assay_descriptions(rsid_eaids_tsv, assays_tsv, all_rids)

    for assay, recs in hf_records.items():
        dst = out_dir / f"{assay}.jsonl"
        matched = 0
        with dst.open("w", encoding="utf-8") as fout:
            for r in recs:
                rid = int(r["reactant_set_id"])
                b = bdb.get(rid)
                if b is None:
                    continue
                aff = None
                for col in ASSAY_ENDPOINTS[assay]:
                    parsed = parse_affinity_cell(b[col])
                    if parsed is not None:
                        aff = {"type": COL_TO_TYPE[col], **parsed}
                        break
                sd = r["structured_description"]
                if isinstance(sd, str):
                    sd = json.loads(sd)
                out_rec = {
                    "reactant_set_id": rid,
                    "pmid": int(r["pmid"]),
                    "assay_type": assay,
                    "protein": b["protein"],
                    "uniprot": b["uniprot"],
                    "sequence": b["sequence"],
                    "ligand": {"smiles": b["smiles"]},
                    "affinity_data": aff,
                    "DESCRIPTION": descs.get(rid, ""),
                    "structured_description": sd,
                }
                fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                matched += 1
        print(f"[reconstruct] {assay.upper():3s}: matched {matched:,} / {len(recs):,} -> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--bindingdb-tsv", type=Path, required=True)
    ap.add_argument("--rsid-eaids-tsv", type=Path, default=None)
    ap.add_argument("--assays-tsv", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("data/reconstructed"))
    ap.add_argument("--assays", nargs="+", default=["itc", "spr", "rba", "fpa"])
    args = ap.parse_args()
    reconstruct(
        args.hf_dir,
        args.bindingdb_tsv,
        args.out_dir,
        rsid_eaids_tsv=args.rsid_eaids_tsv,
        assays_tsv=args.assays_tsv,
        assays=tuple(args.assays),
    )


if __name__ == "__main__":
    main()
