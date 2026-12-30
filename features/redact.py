#!/usr/bin/env python3
"""Field redaction, one-liner text redaction, and canonical protocol serialization (Tables S6 & S11).

Removes fields that can directly leak target/ligand identity, compound potency
(e.g., concentration ranges centered around Kd/Ki/IC50), or post-hoc assay outcome
metadata prior to numeric parsing and text embedding. Also provides Table S11
redaction utilities for BindingDB's native one-line `DESCRIPTION` strings.
"""
from __future__ import annotations

import copy
import html
import json
import re
from pathlib import Path
from typing import Any

NULL_TOKENS = {"", "null", "none", "n/a", "na", "not_reported", "not reported", "unknown"}


def load_redacted_fields(config: Path | str | dict[str, Any]) -> set[str]:
    """Load the set of redacted dotted field paths from a YAML config or dict."""
    if isinstance(config, (str, Path)):
        import yaml

        with Path(config).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = config
    return set(cfg.get("redacted_fields") or [])


def is_null_value(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip().lower() in NULL_TOKENS
    if isinstance(val, (list, dict)):
        return len(val) == 0
    return False


def get_nested_value(obj: dict[str, Any] | None, path: str) -> Any:
    """Retrieve a value from a nested dict via dotted path."""
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _delete_path(obj: dict[str, Any], parts: list[str]) -> None:
    if not isinstance(obj, dict) or not parts:
        return
    key = parts[0]
    if key not in obj:
        return
    if len(parts) == 1:
        obj[key] = None
    else:
        _delete_path(obj[key], parts[1:])


def redact_structured_description(
    desc: dict[str, Any] | None,
    redacted_paths: set[str],
) -> dict[str, Any]:
    """Return a deep copy of `desc` with all `redacted_paths` set to None."""
    if not isinstance(desc, dict):
        return {}
    out = copy.deepcopy(desc)
    for path in redacted_paths:
        _delete_path(out, path.split("."))
    return out


def flatten_non_null_leaves(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Flatten non-null leaf values of a nested protocol dict into `(path, value_str)`."""
    items: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            items.extend(flatten_non_null_leaves(v, sub))
    elif isinstance(obj, list):
        non_null = [x for x in obj if not is_null_value(x)]
        if non_null:
            formatted = ", ".join(
                json.dumps(x, ensure_ascii=False) if isinstance(x, (dict, list)) else str(x).strip()
                for x in non_null
            )
            items.append((prefix, formatted))
    elif not is_null_value(obj):
        items.append((prefix, str(obj).strip()))
    return items


def format_whole_description(
    desc: dict[str, Any] | None,
    redacted_paths: set[str] | None = None,
) -> str:
    """Serialize a structured protocol into a canonical whole-protocol text string."""
    cleaned = redact_structured_description(desc, redacted_paths or set())
    leaves = flatten_non_null_leaves(cleaned)
    return "; ".join(f"{k}: {v}" for k, v in leaves)


def extract_text_field(
    desc: dict[str, Any] | None,
    field_path: str,
    redacted_paths: set[str] | None = None,
) -> str:
    """Extract a single text field (or `__whole_description__`) after redaction."""
    rset = redacted_paths or set()
    if field_path == "__whole_description__":
        return format_whole_description(desc, rset)
    if field_path in rset:
        return ""
    val = get_nested_value(desc, field_path)
    if is_null_value(val):
        return ""
    if isinstance(val, dict):
        leaves = flatten_non_null_leaves(redact_structured_description(val, set()))
        return "; ".join(f"{k}: {v}" for k, v in leaves)
    if isinstance(val, list):
        parts = [str(x).strip() for x in val if not is_null_value(x)]
        return ", ".join(parts)
    return str(val).strip()


# ---------------------------------------------------------------------------
# BindingDB One-Line Description Redaction (Supporting Information Table S11)
# ---------------------------------------------------------------------------

ONELINER_REDACTION_PROMPTS: dict[str, str] = {
    "spr": (
        "You are a strict scientific text redaction engine for Surface Plasmon Resonance (SPR) assay descriptions.\n"
        "Redact leaked biological, chemical, concentration, kinetic-dissociation, and data-analysis information from a "
        "BindingDB SPR assay description to match the SPR redacted schema (Table S6), while preserving ALL allowed "
        "experimental protocol conditions verbatim.\n\n"
        "REDACT:\n"
        "1. Target protein/receptor/enzyme identity, domains/subunits, isoforms, mutants, residue ranges, and MW -> 'target protein' (keep tags like biotinylated, His-tagged, GST-tagged, recombinant).\n"
        "2. Species, organism, strain, tissue, cell line, and expression host/system (e.g., human, mouse, E. coli, HEK293, Sf9, '(unknown origin)').\n"
        "3. Analyte/test compound/competitor/partner molecule identity -> 'test compound' / 'competitor ligand'.\n"
        "4. Analyte AND immobilization concentrations/ranges (retain running buffer & coupling reagent concentrations).\n"
        "5. Dissociation time/phase duration (retain association/contact/injection/incubation times).\n"
        "6. Regeneration solutions/steps.\n"
        "7. Reference surfaces, blank injections, zero-concentration controls, solvent correction, double-referencing.\n"
        "8. Fitting models (1:1 Langmuir, steady-state affinity, global fitting) and data-analysis software.\n"
        "9. Any explicit reported affinity or kinetic values.\n\n"
        "Output ONLY the clean redacted description text."
    ),
    "fpa": (
        "You are a strict scientific text redaction engine for Fluorescence Polarization / Anisotropy (FPA) assay descriptions.\n"
        "Redact leaked biological, tracer-identity, concentration, control, and data-analysis information from a "
        "BindingDB FPA assay description to match the FPA redacted schema (Table S6), while preserving ALL allowed "
        "experimental protocol conditions verbatim.\n\n"
        "REDACT:\n"
        "1. Target protein/enzyme/receptor identity, domains/subunits, isoforms, mutants, residue ranges, MW -> 'target protein' (keep tags & recombinant).\n"
        "2. Expression host, cell line, tissue, and '(unknown origin)' (RETAIN biological species such as human/mouse/rat when stated).\n"
        "3. Specific fluorescent tracer/probe/substrate/peptide names & amino-acid sequences -> generic tracer type + fluorophore (RETAIN fluorophore name & generic type).\n"
        "4. Test compound / positive control names, IDs, and chemical names -> 'test compound'.\n"
        "5. Protein, tracer, and test compound concentrations/ranges and tracer Kd values (retain buffer/detergent/DMSO concentrations).\n"
        "6. Controls, Z', assay window (mP), equilibrium confirmation, DMSO tolerance, fitting models, Hill slope, normalization, replicates, software, artifact checks.\n"
        "7. Any explicit reported affinity values.\n\n"
        "Output ONLY the clean redacted description text."
    ),
}


def clean_oneliner_html(text: str) -> str:
    """Unescape HTML entities and repair common double-encoded UTF-8 sequences."""
    s = html.unescape(str(text or ""))
    try:
        s = s.encode("latin-1").decode("utf-8")
    except Exception:
        pass
    return re.sub(r"\s+", " ", s).strip()


# Patterns used by the deterministic rule-based Table S6-aligned one-liner redactor
_RESIDUE_RANGE_RE = re.compile(
    r"\(\s*(?:residues?\s*|aa\s*)?\d+\s*(?:to|-|–|—)\s*\d+\s*(?:residues?|aa)?\s*\)",
    re.IGNORECASE,
)
_EXPRESSION_HOST_RE = re.compile(
    r"\bexpressed\s+in\s+(?:(?:Escherichia\s+coli|E\.\s*coli)(?:\s+[A-Za-z0-9\(\)\-]+)?(?:\s+cells?)?|[A-Za-z0-9\-\(\)\s]+?(?:cell\s+membranes?|cells?|membranes?|baculovirus|bacteria|yeast|insect|mammalian))",
    re.IGNORECASE,
)
_UNKNOWN_ORIGIN_RE = re.compile(r"\(\s*unknown\s+origin\s*\)", re.IGNORECASE)
_SPECIES_RE = re.compile(
    r"\b(?:human|mouse|murine|rat|bovine|porcine|rabbit|canine|monkey|yeast|bacterial|viral|Mycobacterium\s+tuberculosis\s*\S*|Escherichia\s+coli\s*\S*)\b",
    re.IGNORECASE,
)
_DISSOC_TIME_RE = re.compile(
    r"(?:,?\s*(?:with\s+)?(?:a\s+)?dissociation\s+(?:time|phase)\s+(?:of\s+)?(?:at\s+least\s+)?[\d,\.]+\s*(?:s|sec|secs|seconds?|min|mins|minutes?)"
    r"|dissociated\s+for\s+[\d,\.]+\s*(?:s|sec|secs|seconds?|min|mins|minutes?))",
    re.IGNORECASE,
)
_ANALYTE_CONC_RE = re.compile(
    r"(?:\(\s*[\d\.]+\s*(?:to|--|-|–|—)\s*[\d\.]+\s*(?:pM|nM|uM|µM|μM|mM|M)\s*\)"
    r"|\b(?:at|from|ranging\s+from)\s+[\d\.]+\s*(?:(?:to|--|-|–|—)\s*[\d\.]+\s*)?(?:pM|nM|uM|µM|μM|mM|M|ug/mL|µg/mL|mg/mL)\b"
    r"|\bdiluted\s+to\s+[\d\.]+\s*(?:pM|nM|uM|µM|μM|mM|M|ug/mL|µg/mL|mg/mL)\b)",
    re.IGNORECASE,
)
_AFFINITY_VAL_RE = re.compile(
    r"\b(?:Kd|Ki|IC50|EC50)\s*(?:=|<|>|<=|>=|~)\s*[\d\.]+\s*(?:pM|nM|uM|µM|μM|mM|M)\b",
    re.IGNORECASE,
)
_SPR_DROP_SENT_RE = re.compile(
    r"\b(?:regenerat(?:ed|ion)|reference\s+(?:surfaces?|channels?|flow\s*cells?)|zero[\s-]concentration|used\s+as\s+blanks?|double[\s-]referenc|solvent\s+correction|BIAevaluation|Evaluation\s+Software|Scrubber|GraphPad|Prism|1:1\s+Langmuir|steady[\s-]state\s+affinity\s+model|global(?:ly)?\s+fitt|two[\s-]state\s+reaction)\b",
    re.IGNORECASE,
)
_FPA_DROP_SENT_RE = re.compile(
    r"\b(?:Z['′]\s*(?:=|factor|value)|positive\s+control|negative\s+control|high[\s-]signal\s+control|low[\s-]signal\s+control|assay\s+window|4[\s-]parameter|Hill\s+(?:slope|equation)|Cheng[\s-]Prusoff|nonlinear\s+regression|GraphPad|Prism|Origin|Excel|DMSO\s+tolerance|inner[\s-]filter|aggregation\s+check|fluorescence\s+interference)\b",
    re.IGNORECASE,
)


def redact_oneliner_rules(
    text: str,
    assay: str,
    known_terms: list[str] | None = None,
) -> str:
    """Deterministic Table S6-aligned redaction of a BindingDB one-line `DESCRIPTION`.

    Removes known target/protein/ligand terms, residue ranges, expression hosts,
    species (for SPR), analyte/immobilization concentrations, dissociation times,
    explicit affinity numbers, and sentences containing regeneration, reference
    subtraction, control, fitting-model, or software leakage.
    """
    s = clean_oneliner_html(text)
    if not s:
        return ""

    assay_l = assay.lower()

    # 1. Remove entire sentences carrying regeneration/reference/fitting/software/control leakage
    drop_re = _SPR_DROP_SENT_RE if assay_l == "spr" else _FPA_DROP_SENT_RE
    sents = re.split(r"(?<=[.;])\s+", s)
    kept_sents = [sent for sent in sents if not drop_re.search(sent)]
    s = " ".join(kept_sents).strip() if kept_sents else s

    # 2. Redact known target/protein/analyte terms supplied from record metadata
    if known_terms:
        for term in sorted({t.strip() for t in known_terms if t and len(t.strip()) >= 3}, key=len, reverse=True):
            s = re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", "target protein", s, flags=re.IGNORECASE)

    # 3. Redact residue ranges, expression hosts, unknown origin, and (for SPR) species
    s = _RESIDUE_RANGE_RE.sub("", s)
    s = _EXPRESSION_HOST_RE.sub("", s)
    s = _UNKNOWN_ORIGIN_RE.sub("", s)
    if assay_l == "spr":
        s = _SPECIES_RE.sub("", s)

    # 4. Redact dissociation durations, analyte/immobilization concentrations, and explicit affinity values
    s = _DISSOC_TIME_RE.sub("", s)
    s = _ANALYTE_CONC_RE.sub("", s)
    s = _AFFINITY_VAL_RE.sub("", s)

    # Clean up duplicate placeholders and stray punctuation/whitespace
    s = re.sub(r"(?:\btarget protein\b\s*){2,}", "target protein ", s, flags=re.IGNORECASE)
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ;,")
    return s


def redact_oneliners_llm(
    unique_items: list[tuple[str, list[str]]],
    assay: str,
    model_name: str = "Qwen/Qwen3.5-27B",
    device: str = "cuda:0",
) -> dict[str, str]:
    """LLM-based Table S11 one-liner redaction (as used in the manuscript's SPR/FPA runs).

    Args:
        unique_items: List of `(raw_description, known_terms)` pairs.
        assay: Assay type (`"spr"` or `"fpa"`).
        model_name: Local Transformers model repo or path (default `Qwen/Qwen3.5-27B`).
        device: Torch device string.

    Returns:
        Dict mapping each original `raw_description` to its redacted string.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys_prompt = ONELINER_REDACTION_PROMPTS.get(assay.lower(), ONELINER_REDACTION_PROMPTS["spr"])
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map={"": device}
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map={"": device}
        )
    model.eval()

    results: dict[str, str] = {}
    for raw_desc, terms in unique_items:
        clean_desc = clean_oneliner_html(raw_desc)
        if not clean_desc:
            results[raw_desc] = ""
            continue
        terms_str = "; ".join(terms[:12]) if terms else "(none provided)"
        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": f"Description: {clean_desc}\nKnown target/analyte terms to redact if present: {terms_str}",
            },
        ]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tokenizer([prompt], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=512, do_sample=False)
        red = tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        results[raw_desc] = re.sub(r"\s+", " ", red)
    return results
