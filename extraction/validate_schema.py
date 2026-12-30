#!/usr/bin/env python3
"""Schema compliance validator and field-coverage reporter for Assay-Aware BindingDB."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from jsonschema import Draft7Validator

SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"
RBA_EMPTY_PLACEHOLDERS = {"Not specified", "Not reported"}


def load_schema(assay: str) -> dict[str, Any]:
    path = SCHEMAS_DIR / f"{assay.lower()}.json"
    if not path.exists():
        raise FileNotFoundError(f"Schema not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_record(sd: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Return a list of schema-validation error strings (empty if valid)."""
    validator = Draft7Validator(schema)
    return [f"{'.'.join(str(p) for p in err.absolute_path)}: {err.message}" for err in validator.iter_errors(sd)]


def iter_leaves(obj: Any, prefix: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "pmid":
                continue
            path = f"{prefix}.{k}" if prefix else k
            yield from iter_leaves(v, path)
    else:
        yield prefix, obj


def validate_jsonl(assay: str, jsonl_path: Path, max_errors_to_print: int = 10) -> dict[str, Any]:
    schema = load_schema(assay)
    empty_vals = RBA_EMPTY_PLACEHOLDERS if assay.lower() == "rba" else set()
    n_total = n_nonnull = n_valid = n_invalid = 0
    populated_counts: list[int] = []
    field_hits: Counter[str] = Counter()
    sample_errors: list[tuple[Any, list[str]]] = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            n_total += 1
            sd = rec.get("structured_description")
            if sd is None:
                continue
            if isinstance(sd, str):
                sd = json.loads(sd)
            n_nonnull += 1
            if isinstance(sd, dict) and "pmid" not in sd and rec.get("pmid") is not None:
                sd_to_check = {"pmid": str(rec["pmid"]), **sd}
            else:
                sd_to_check = sd
            errs = validate_record(sd_to_check, schema)
            if errs:
                n_invalid += 1
                if len(sample_errors) < max_errors_to_print:
                    sample_errors.append((rec.get("reactant_set_id"), errs[:3]))
            else:
                n_valid += 1
            leaves = list(iter_leaves(sd))
            filled = 0
            for path, val in leaves:
                if val is not None and val not in empty_vals:
                    filled += 1
                    field_hits[path] += 1
            populated_counts.append(filled)

    report = {
        "assay": assay,
        "total_rows": n_total,
        "non_null_rows": n_nonnull,
        "schema_valid": n_valid,
        "schema_invalid": n_invalid,
        "median_populated_fields": sorted(populated_counts)[len(populated_counts) // 2] if populated_counts else 0,
        "mean_populated_fields": sum(populated_counts) / len(populated_counts) if populated_counts else 0.0,
    }
    print(json.dumps(report, indent=2))
    for rid, errs in sample_errors:
        print(f"  [invalid rid={rid}] {errs}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assay", required=True, choices=["itc", "spr", "rba", "fpa"])
    ap.add_argument("--jsonl", type=Path, required=True)
    args = ap.parse_args()
    validate_jsonl(args.assay, args.jsonl)


if __name__ == "__main__":
    main()
