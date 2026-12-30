#!/usr/bin/env python3
"""Extraction-quality evaluation (Section 3.2 of the manuscript).

Evaluates extracted `structured_description` records against human-curated
reference annotations at the leaf-field level:
  - categorical   : exact match after Unicode (NFKC), case, and whitespace normalization
  - numeric_scalar: parsed number compared within 2% relative tolerance
  - numeric_range : lower and upper endpoints compared within 2% relative tolerance
  - free_text     : LLM judge (Equivalent=1.0, Incomplete=0.5, Incorrect=0.0) plus
                    exact normalized match as a judge-free lower bound

Reports Presence (Precision, Recall, F1), Content Accuracy (rule-based and
judge-assisted), per-field-type Content Accuracy, and Overall Field Accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"
RTOL = 0.02
LABEL_SCORE = {"Equivalent": 1.0, "Incomplete": 0.5, "Incorrect": 0.0}

CATEGORICAL_EXTRA = {
    "itc": {"instrument.model"},
    "spr": {"instrument.manufacturer", "instrument.model", "sensor_chip.type", "sensor_chip.manufacturer"},
    "rba": {
        "biological_preparation.species",
        "separation_and_detection.detection_instrument",
        "data_analysis.replicates.technical_replicates",
    },
    "fpa": {
        "biological_preparation.source_type",
        "biological_preparation.species",
        "fluorescent_tracer.tracer_type",
        "fluorescent_tracer.fluorophore",
        "fluorescent_tracer.kd_value.source",
        "detection.instrument",
        "data_analysis.replicates.technical_replicates",
    },
}
NUMERIC_SCALAR = {
    "itc": {
        "protein.solution_volume",
        "assay_conditions.pH",
        "assay_conditions.temperature_c",
        "assay_conditions.stirring_speed",
        "assay_conditions.injection_parameters.first_volume",
        "assay_conditions.injection_parameters.subsequent_volume",
        "assay_conditions.injection_parameters.duration",
        "assay_conditions.injection_parameters.spacing",
        "assay_conditions.injection_parameters.total_count",
    },
    "spr": {
        "immobilization.concentration_for_immobilization",
        "assay_conditions.pH",
        "assay_conditions.assay_flow_rate",
        "assay_conditions.temperature_c",
    },
    "rba": {
        "radioligand.concentration_used",
        "radioligand.kd_value.value",
        "nsb_definition.compound_concentration",
        "assay_conditions.pH",
        "assay_conditions.incubation_temperature",
        "assay_conditions.total_assay_volume",
        "data_analysis.hill_slope_reported.value",
        "data_analysis.replicates.independent_experiments",
    },
    "fpa": {
        "fluorescent_tracer.excitation_wavelength_nm",
        "fluorescent_tracer.emission_wavelength_nm",
        "fluorescent_tracer.concentration_used",
        "fluorescent_tracer.kd_value.value",
        "assay_controls.z_prime_reported.value",
        "assay_conditions.ph",
        "assay_conditions.incubation_temperature",
        "assay_conditions.total_assay_volume",
        "data_analysis.hill_slope_reported.value",
        "data_analysis.replicates.independent_experiments",
    },
}
NUMERIC_RANGE = {
    "itc": {"protein.concentration", "ligand.concentration"},
    "spr": {
        "immobilization.density_ru",
        "assay_conditions.association_time_s",
        "assay_conditions.dissociation_time_s",
    },
    "rba": {"radioligand.specific_activity.value", "assay_conditions.incubation_time"},
    "fpa": {"biological_preparation.protein_concentration", "assay_conditions.incubation_time"},
}

NUM_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
APPROX_RE = re.compile(r"^(?:~|approximately\s+|approx\.?\s+|about\s+|ca\.?\s*|circa\s+)", re.I)
INEQ_RE = re.compile(r"^(>=|<=|≥|≤|>|<)\s*")
SAME_TEXT = {"ambient temperature": "room temperature", "ambient": "room temperature", "rt": "room temperature"}


def schema_leaves(node: dict[str, Any], path: tuple[str, ...] = ()):
    t = node.get("type")
    ts = t if isinstance(t, list) else [t]
    if "object" in ts and "properties" in node:
        for k, v in node["properties"].items():
            yield from schema_leaves(v, path + (k,))
    else:
        yield ".".join(path), node


def get_field_specs(assay: str) -> dict[str, dict[str, str]]:
    schema = json.loads((SCHEMAS_DIR / f"{assay}.json").read_text(encoding="utf-8"))
    specs: dict[str, dict[str, str]] = {}
    for path, node in schema_leaves(schema):
        if path == "pmid":
            continue
        if node.get("enum") or path in CATEGORICAL_EXTRA[assay]:
            ftype = "categorical"
        elif path in NUMERIC_RANGE[assay]:
            ftype = "numeric_range"
        elif path in NUMERIC_SCALAR[assay]:
            ftype = "numeric_scalar"
        else:
            ftype = "free_text"
        specs[path] = {"type": ftype, "description": node.get("description", "")}
    return specs


def flatten_record(sd: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sd.items():
        if k == "pmid":
            continue
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten_record(v, path))
        else:
            out[path] = v
    return out


def norm_text(v: Any) -> str | None:
    if v is None:
        return None
    s = unicodedata.normalize("NFKC", str(v)).replace("µ", "u").replace("μ", "u")
    s = re.sub(r"\s+", " ", s).strip().lower()
    s = SAME_TEXT.get(s, s)
    return s or None


def is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def parse_num_interval(v: Any) -> tuple[str, float, float] | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        x = float(v)
        return ("", x, x) if math.isfinite(x) else None
    s = norm_text(v)
    if not s:
        return None
    s = APPROX_RE.sub("", s).strip()
    qual = ""
    m_q = INEQ_RE.match(s)
    if m_q:
        qual = m_q.group(1).replace("≥", ">=").replace("≤", "<=")
        s = s[m_q.end() :].strip()
    # Center value for 'x ± err'
    m_pm = re.match(rf"^({NUM_RE})\s*(?:\+/-|±)\s*{NUM_RE}$", s)
    if m_pm:
        x = float(m_pm.group(1))
        return (qual, x, x)
    # Range 'a-b' or 'a to b'
    m_rng = re.match(rf"^({NUM_RE})\s*(?:-|–|—|to)\s*({NUM_RE})$", s)
    if m_rng:
        lo, hi = float(m_rng.group(1)), float(m_rng.group(2))
        return (qual, min(lo, hi), max(lo, hi))
    m_one = re.match(rf"^({NUM_RE})$", s)
    if m_one:
        x = float(m_one.group(1))
        return (qual, x, x)
    return None


def close_within_rtol(a: float, b: float, rtol: float = RTOL) -> bool:
    if a == b:
        return True
    return abs(a - b) <= rtol * max(abs(a), abs(b))


def compare_field(ftype: str, pred: Any, ref: Any) -> float:
    if ftype == "categorical":
        return 1.0 if norm_text(pred) == norm_text(ref) else 0.0
    if ftype in ("numeric_scalar", "numeric_range"):
        pa, pb = parse_num_interval(pred), parse_num_interval(ref)
        if pa is not None and pb is not None:
            if pa[0] != pb[0]:
                return 0.0
            return 1.0 if (close_within_rtol(pa[1], pb[1]) and close_within_rtol(pa[2], pb[2])) else 0.0
        return 1.0 if norm_text(pred) == norm_text(ref) else 0.0
    return 1.0 if norm_text(pred) == norm_text(ref) else 0.0


def judge_key(assay: str, field: str, pred: Any, ref: Any) -> str:
    payload = json.dumps([assay, field, norm_text(pred), norm_text(ref)], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def evaluate(
    assay: str,
    pred_jsonl: Path,
    ref_jsonl: Path,
    judge_cache_jsonl: Path | None = None,
) -> dict[str, Any]:
    specs = get_field_specs(assay)
    preds = {
        str(r["reactant_set_id"]): (
            json.loads(r["structured_description"])
            if isinstance(r["structured_description"], str)
            else r["structured_description"]
        )
        for r in (json.loads(l) for l in pred_jsonl.open("r", encoding="utf-8") if l.strip())
    }
    refs = {
        str(r["reactant_set_id"]): (
            json.loads(r["structured_description"])
            if isinstance(r["structured_description"], str)
            else r["structured_description"]
        )
        for r in (json.loads(l) for l in ref_jsonl.open("r", encoding="utf-8") if l.strip())
    }
    jcache: dict[str, str] = {}
    if judge_cache_jsonl and judge_cache_jsonl.exists():
        for line in judge_cache_jsonl.open("r", encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                jcache[obj["key"]] = obj["label"]

    shared_ids = sorted(set(preds) & set(refs))
    tp = fp = fn = tn = 0
    rule_sum = judge_sum = 0.0
    by_type: dict[str, list[float]] = defaultdict(list)

    for rid in shared_ids:
        p_flat = flatten_record(preds[rid] or {})
        r_flat = flatten_record(refs[rid] or {})
        for field, spec in specs.items():
            pv, rv = p_flat.get(field), r_flat.get(field)
            pm, rm = is_missing(pv), is_missing(rv)
            if pm and rm:
                tn += 1
            elif not pm and rm:
                fp += 1
            elif pm and not rm:
                fn += 1
            else:
                tp += 1
                ftype = spec["type"]
                rs = compare_field(ftype, pv, rv)
                rule_sum += rs
                if ftype == "free_text" and rs < 1.0:
                    jk = judge_key(assay, field, pv, rv)
                    js = LABEL_SCORE[jcache[jk]] if jk in jcache else rs
                else:
                    js = rs
                judge_sum += js
                by_type[ftype].append(js)

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    total_pairs = tp + fp + fn + tn
    summary = {
        "assay": assay,
        "shared_records": len(shared_ids),
        "presence": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1},
        "content_accuracy_rule": rule_sum / tp if tp else 0.0,
        "content_accuracy_judge": judge_sum / tp if tp else 0.0,
        "overall_field_accuracy_judge": (tn + judge_sum) / total_pairs if total_pairs else 0.0,
        "by_field_type": {k: (sum(v) / len(v) if v else 0.0) for k, v in by_type.items()},
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assay", required=True, choices=["itc", "spr", "rba", "fpa"])
    ap.add_argument("--pred-jsonl", type=Path, required=True)
    ap.add_argument("--ref-jsonl", type=Path, required=True)
    ap.add_argument("--judge-cache", type=Path, default=None)
    args = ap.parse_args()
    evaluate(args.assay, args.pred_jsonl, args.ref_jsonl, args.judge_cache)


if __name__ == "__main__":
    main()
