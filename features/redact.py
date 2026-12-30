#!/usr/bin/env python3
"""Field redaction and canonical protocol text serialization (Table S6).

Removes fields that can directly leak target/ligand identity, compound potency
(e.g., concentration ranges centered around Kd/Ki/IC50), or post-hoc assay outcome
metadata prior to numeric parsing and text embedding.
"""
from __future__ import annotations

import copy
import json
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
