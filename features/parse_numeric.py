#!/usr/bin/env python3
"""Numeric protocol field parsing, unit normalization, and train-only standardization.

Each configured numeric field produces a `(lower, upper)` slot pair:
  - A reported range populates both `lower` and `upper`.
  - A single reported scalar populates both `lower` and `upper` identically.
  - Missing or redacted fields produce `(NaN, NaN)` and are masked (`mask=False`).

Standardization (`TrainScaler`) is always fit strictly on the training split of each
seed after applying optional `log10(value * scale)` transforms, ensuring zero data
leakage from validation or test splits.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from features.redact import get_nested_value, is_null_value

_NUM_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_RANGE_RE = re.compile(
    rf"({_NUM_RE})\s*(?:to|–|—|-|~|\.\.)\s*({_NUM_RE})",
    re.IGNORECASE,
)
_PM_RE = re.compile(rf"({_NUM_RE})\s*(?:±|\+/-)\s*({_NUM_RE})")
_SINGLE_RE = re.compile(rf"({_NUM_RE})")

# Unit conversion factors into canonical SI-like base units within each physical dimension
_UNIT_DIMS: dict[str, tuple[str, float]] = {
    # Molarity -> M
    "m": ("molar", 1.0),
    "mm": ("molar", 1e-3),
    "um": ("molar", 1e-6),
    "µm": ("molar", 1e-6),
    "μm": ("molar", 1e-6),
    "nm": ("molar", 1e-9),
    "pm": ("molar", 1e-12),
    "fm": ("molar", 1e-15),
    # Volume -> L
    "l": ("volume", 1.0),
    "ml": ("volume", 1e-3),
    "ul": ("volume", 1e-6),
    "µl": ("volume", 1e-6),
    "μl": ("volume", 1e-6),
    "nl": ("volume", 1e-9),
    # Mass -> g
    "g": ("mass", 1.0),
    "mg": ("mass", 1e-3),
    "ug": ("mass", 1e-6),
    "µg": ("mass", 1e-6),
    "μg": ("mass", 1e-6),
    "ng": ("mass", 1e-9),
    # Mass concentration -> g/L
    "g/l": ("mass_conc", 1.0),
    "mg/ml": ("mass_conc", 1.0),
    "ug/ml": ("mass_conc", 1e-3),
    "µg/ml": ("mass_conc", 1e-3),
    "μg/ml": ("mass_conc", 1e-3),
    "ng/ml": ("mass_conc", 1e-6),
    "ug/ul": ("mass_conc", 1.0),
    "mg/l": ("mass_conc", 1e-3),
    # Mass per assay -> g/assay
    "mg/assay": ("mass_per_assay", 1e-3),
    "ug/assay": ("mass_per_assay", 1e-6),
    "µg/assay": ("mass_per_assay", 1e-6),
    "μg/assay": ("mass_per_assay", 1e-6),
    "ug/well": ("mass_per_assay", 1e-6),
    "µg/well": ("mass_per_assay", 1e-6),
    "ug/tube": ("mass_per_assay", 1e-6),
    "µg/tube": ("mass_per_assay", 1e-6),
    "ng/assay": ("mass_per_assay", 1e-9),
    # Cell concentration / count
    "cells/ml": ("cell_conc", 1.0),
    "cells/l": ("cell_conc", 1e-3),
    "cells/assay": ("cell_count", 1.0),
    "cells/well": ("cell_count", 1.0),
    "cells/tube": ("cell_count", 1.0),
    # Time -> s
    "s": ("time", 1.0),
    "sec": ("time", 1.0),
    "secs": ("time", 1.0),
    "second": ("time", 1.0),
    "seconds": ("time", 1.0),
    "ms": ("time", 1e-3),
    "min": ("time", 60.0),
    "mins": ("time", 60.0),
    "minute": ("time", 60.0),
    "minutes": ("time", 60.0),
    "h": ("time", 3600.0),
    "hr": ("time", 3600.0),
    "hrs": ("time", 3600.0),
    "hour": ("time", 3600.0),
    "hours": ("time", 3600.0),
    # Flow rate -> L/s
    "ul/min": ("flow", 1e-6 / 60.0),
    "µl/min": ("flow", 1e-6 / 60.0),
    "μl/min": ("flow", 1e-6 / 60.0),
    "ml/min": ("flow", 1e-3 / 60.0),
    "ul/s": ("flow", 1e-6),
    "µl/s": ("flow", 1e-6),
    # Specific activity -> Ci/mmol
    "ci/mmol": ("spec_act", 1.0),
    "gbq/mmol": ("spec_act", 1.0 / 37.0),
    "tbq/mmol": ("spec_act", 1000.0 / 37.0),
    # Wavelength -> nm
    "nm_wave": ("wavelength", 1.0),
    # Direct dimensionless / named units
    "ru": ("ru", 1.0),
    "rpm": ("rpm", 1.0),
    "degc": ("temp", 1.0),
    "°c": ("temp", 1.0),
    "c": ("temp", 1.0),
    "1": ("dimless", 1.0),
}


def _normalize_unit_token(u: str) -> str:
    s = u.strip().replace("μ", "µ").replace(" ", "").lower()
    s = s.replace("µm", "um").replace("µl", "ul").replace("µg", "ug")
    return s


def _detect_unit_in_text(text: str, target_unit: str) -> str | None:
    """Detect a unit token inside a free-text quantity string."""
    t_norm = text.replace("μ", "µ").replace(" ", "").lower()
    t_norm = t_norm.replace("µ", "u")
    target_norm = _normalize_unit_token(target_unit)
    # Match longer compound units first
    candidates = [
        "cells/assay", "cells/well", "cells/tube", "cells/ml", "cells/l",
        "mg/assay", "ug/assay", "ng/assay", "ug/well", "ug/tube",
        "mg/ml", "ug/ml", "ng/ml", "ug/ul", "g/l", "mg/l",
        "ci/mmol", "gbq/mmol", "tbq/mmol",
        "ul/min", "ml/min", "ul/s",
        "hours", "hour", "hrs", "hr", "minutes", "minute", "mins", "min", "seconds", "second", "secs", "sec",
        "rpm", "ru", "°c", "degc",
        "mm", "um", "nm", "pm", "fm",
        "ml", "ul", "nl",
        "mg", "ug", "ng",
        "ms",
    ]
    for cand in candidates:
        if re.search(rf"(?<![a-z]){re.escape(cand)}(?![a-z])", t_norm):
            return cand
    # Single-letter units require stricter word-boundary checks
    for cand in ("m", "l", "g", "s", "h", "c"):
        if re.search(rf"(?:\d|\s){cand}(?![a-z/])", t_norm):
            return cand
    return target_norm if target_norm in _UNIT_DIMS else None


def _convert_value(val: float, src_unit: str | None, target_unit: str) -> float | None:
    t_norm = _normalize_unit_token(target_unit)
    if t_norm in ("1", "degc", "ru", "rpm", "nm"):
        # Handle wavelength nm separately from nanomolar nm
        if t_norm == "nm":
            return val
        if t_norm == "degc" and src_unit and src_unit.lower() in ("k", "kelvin"):
            return val - 273.15
        if src_unit is None:
            return val
        if _normalize_unit_token(src_unit) == t_norm or t_norm == "1":
            return val
    if src_unit is None:
        return val
    s_norm = _normalize_unit_token(src_unit)
    if s_norm == t_norm:
        return val
    if s_norm in _UNIT_DIMS and t_norm in _UNIT_DIMS:
        s_dim, s_fac = _UNIT_DIMS[s_norm]
        t_dim, t_fac = _UNIT_DIMS[t_norm]
        if s_dim == t_dim:
            return val * (s_fac / t_fac)
        return None
    return val


def parse_range_and_unit(
    raw: Any,
    target_unit: str,
    require_unit_match: bool = False,
) -> tuple[float, float]:
    """Parse a raw scalar, range, or dict into `(lower, upper)` in `target_unit`."""
    if is_null_value(raw):
        return (math.nan, math.nan)

    if isinstance(raw, (int, float)):
        if require_unit_match:
            return (math.nan, math.nan)
        v = float(raw)
        return (v, v) if math.isfinite(v) else (math.nan, math.nan)

    if isinstance(raw, dict):
        # Handle {"value": ..., "unit": ...} or {"low": ..., "high": ...}
        if "value" in raw:
            sub_unit = raw.get("unit")
            lo, hi = parse_range_and_unit(raw["value"], target_unit, require_unit_match=False)
            if sub_unit:
                c_lo = _convert_value(lo, str(sub_unit), target_unit) if math.isfinite(lo) else None
                c_hi = _convert_value(hi, str(sub_unit), target_unit) if math.isfinite(hi) else None
                if c_lo is None or c_hi is None:
                    return (math.nan, math.nan)
                return (min(c_lo, c_hi), max(c_lo, c_hi))
            return (lo, hi)
        lo_raw = raw.get("low", raw.get("min", raw.get("lower")))
        hi_raw = raw.get("high", raw.get("max", raw.get("upper")))
        if lo_raw is not None or hi_raw is not None:
            lo = float(lo_raw) if lo_raw is not None else float(hi_raw)
            hi = float(hi_raw) if hi_raw is not None else float(lo_raw)
            sub_unit = raw.get("unit")
            c_lo = _convert_value(lo, str(sub_unit) if sub_unit else None, target_unit)
            c_hi = _convert_value(hi, str(sub_unit) if sub_unit else None, target_unit)
            if c_lo is None or c_hi is None:
                return (math.nan, math.nan)
            return (min(c_lo, c_hi), max(c_lo, c_hi))
        return (math.nan, math.nan)

    text = str(raw).strip()
    if not text or text.lower() in ("not_reported", "none", "null", "n/a", "room temperature"):
        if text.lower() == "room temperature" and _normalize_unit_token(target_unit) == "degc":
            return (22.0, 25.0)
        return (math.nan, math.nan)

    detected_unit = _detect_unit_in_text(text, target_unit)
    if require_unit_match:
        t_norm = _normalize_unit_token(target_unit)
        if detected_unit is None:
            return (math.nan, math.nan)
        s_norm = _normalize_unit_token(detected_unit)
        if s_norm not in _UNIT_DIMS or t_norm not in _UNIT_DIMS:
            return (math.nan, math.nan)
        if _UNIT_DIMS[s_norm][0] != _UNIT_DIMS[t_norm][0]:
            return (math.nan, math.nan)

    # Try +/- first (treat center value as scalar)
    m_pm = _PM_RE.search(text)
    if m_pm:
        v = float(m_pm.group(1))
        cv = _convert_value(v, detected_unit, target_unit)
        return (cv, cv) if cv is not None and math.isfinite(cv) else (math.nan, math.nan)

    # Try explicit range
    m_rng = _RANGE_RE.search(text)
    if m_rng:
        a, b = float(m_rng.group(1)), float(m_rng.group(2))
        ca = _convert_value(a, detected_unit, target_unit)
        cb = _convert_value(b, detected_unit, target_unit)
        if ca is None or cb is None or not (math.isfinite(ca) and math.isfinite(cb)):
            return (math.nan, math.nan)
        return (min(ca, cb), max(ca, cb))

    # Single scalar
    m_s = _SINGLE_RE.search(text)
    if m_s:
        v = float(m_s.group(1))
        cv = _convert_value(v, detected_unit, target_unit)
        return (cv, cv) if cv is not None and math.isfinite(cv) else (math.nan, math.nan)

    return (math.nan, math.nan)


def extract_numeric_matrix(
    descriptions: list[dict[str, Any] | None],
    numeric_specs: list[dict[str, Any]],
    redacted_paths: set[str] | None = None,
) -> tuple[np.ndarray, list[str], list[dict[str, Any]]]:
    """Build `[N, 2 * len(numeric_specs)]` raw float64 matrix of `(lower, upper)` slots.

    Redacted paths remain present in the matrix as all-NaN columns so downstream
    model dimensions match across redacted and unredacted ablations.
    """
    rset = redacted_paths or set()
    n = len(descriptions)
    n_slots = 2 * len(numeric_specs)
    raw = np.full((n, n_slots), np.nan, dtype=np.float64)
    slot_names: list[str] = []
    slot_specs: list[dict[str, Any]] = []

    for f_idx, spec in enumerate(numeric_specs):
        path = spec["path"]
        unit = spec.get("unit", "1")
        unit_variant = spec.get("unit_variant")
        base_name = f"{path}[{unit_variant}]" if unit_variant else path
        for bound in ("lower", "upper"):
            slot_names.append(f"{base_name}.{bound}")
            slot_specs.append({
                "path": path,
                "bound": bound,
                "unit": unit,
                "canonical_unit": spec.get("canonical_unit", unit),
                "scale": float(spec.get("scale", 1.0)),
                "log10": bool(spec.get("log10", False)),
                "redacted": path in rset,
            })

        if path in rset:
            continue

        require_match = unit_variant is not None
        for i, desc in enumerate(descriptions):
            val = get_nested_value(desc, path)
            lo, hi = parse_range_and_unit(val, unit, require_unit_match=require_match)
            raw[i, 2 * f_idx] = lo
            raw[i, 2 * f_idx + 1] = hi

    return raw, slot_names, slot_specs


class TrainScaler:
    """Train-split-only numeric scaler with optional log10(value * scale) transform."""

    def __init__(self, slot_specs: list[dict[str, Any]]) -> None:
        self.slot_specs = slot_specs
        self.n_slots = len(slot_specs)
        self.mean = np.zeros(self.n_slots, dtype=np.float64)
        self.std = np.ones(self.n_slots, dtype=np.float64)
        self.active = np.zeros(self.n_slots, dtype=bool)

    def _apply_transform(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, d = raw.shape
        assert d == self.n_slots, f"Expected {self.n_slots} numeric slots, got {d}"
        out = np.full((n, d), np.nan, dtype=np.float64)
        for j, spec in enumerate(self.slot_specs):
            col = raw[:, j].astype(np.float64) * float(spec.get("scale", 1.0))
            if spec.get("log10", False):
                valid = np.isfinite(col) & (col > 0.0)
                out[valid, j] = np.log10(col[valid])
            else:
                valid = np.isfinite(col)
                out[valid, j] = col[valid]
        mask = np.isfinite(out)
        return out, mask

    def fit(self, raw_train: np.ndarray) -> "TrainScaler":
        transformed, mask = self._apply_transform(raw_train)
        for j in range(self.n_slots):
            vals = transformed[mask[:, j], j]
            if vals.size == 0:
                self.mean[j] = 0.0
                self.std[j] = 1.0
                self.active[j] = False
            else:
                self.mean[j] = float(vals.mean())
                s = float(vals.std())
                self.std[j] = s if s > 1e-12 else 1.0
                self.active[j] = True
        return self

    def transform(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        transformed, mask = self._apply_transform(raw)
        z = np.zeros_like(transformed, dtype=np.float32)
        for j in range(self.n_slots):
            if not self.active[j]:
                mask[:, j] = False
                continue
            valid = mask[:, j]
            z[valid, j] = ((transformed[valid, j] - self.mean[j]) / self.std[j]).astype(np.float32)
        return z, mask

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_specs": self.slot_specs,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "active": self.active.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainScaler":
        scaler = cls(data["slot_specs"])
        scaler.mean = np.asarray(data["mean"], dtype=np.float64)
        scaler.std = np.asarray(data["std"], dtype=np.float64)
        scaler.active = np.asarray(data["active"], dtype=bool)
        return scaler
