#!/usr/bin/env python3
"""Numeric protocol field parsing, unit normalization, and train-only standardization.

Each configured numeric field produces a `(lower, upper)` slot pair:
  - A reported range (or dilution-series specification with top concentration, fold
    factor, and step count) populates `(lower, upper)`.
  - A single reported scalar populates both `lower` and `upper` identically.
  - Missing, unparseable, or redacted fields produce `(NaN, NaN)` and are masked
    (`mask=False`).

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

# Case-sensitive keys for molarity (`nM`) vs wavelength (`nm`) and FP anisotropy (`r`, `mP`, `mA`)
_UNIT_DIMS: dict[str, tuple[str, float]] = {
    # Molarity -> M (case-sensitive prefix + M)
    "M": ("molar", 1.0),
    "mM": ("molar", 1e-3),
    "uM": ("molar", 1e-6),
    "nM": ("molar", 1e-9),
    "pM": ("molar", 1e-12),
    "fM": ("molar", 1e-15),
    # Wavelength -> nm (lowercase nm)
    "nm": ("wavelength", 1.0),
    # Volume -> L
    "L": ("volume", 1.0),
    "mL": ("volume", 1e-3),
    "ml": ("volume", 1e-3),
    "uL": ("volume", 1e-6),
    "ul": ("volume", 1e-6),
    "nL": ("volume", 1e-9),
    "nl": ("volume", 1e-9),
    # Mass -> g
    "g": ("mass", 1.0),
    "mg": ("mass", 1e-3),
    "ug": ("mass", 1e-6),
    "ng": ("mass", 1e-9),
    # Mass concentration -> g/L
    "g/L": ("mass_conc", 1.0),
    "g/l": ("mass_conc", 1.0),
    "mg/mL": ("mass_conc", 1.0),
    "mg/ml": ("mass_conc", 1.0),
    "ug/mL": ("mass_conc", 1e-3),
    "ug/ml": ("mass_conc", 1e-3),
    "ng/mL": ("mass_conc", 1e-6),
    "ng/ml": ("mass_conc", 1e-6),
    "ug/uL": ("mass_conc", 1.0),
    "ug/ul": ("mass_conc", 1.0),
    "mg/L": ("mass_conc", 1e-3),
    "mg/l": ("mass_conc", 1e-3),
    # Mass per assay -> g/assay
    "mg/assay": ("mass_per_assay", 1e-3),
    "ug/assay": ("mass_per_assay", 1e-6),
    "ug/well": ("mass_per_assay", 1e-6),
    "ug/tube": ("mass_per_assay", 1e-6),
    "ug protein/assay": ("mass_per_assay", 1e-6),
    "ug protein/well": ("mass_per_assay", 1e-6),
    "ug protein/tube": ("mass_per_assay", 1e-6),
    "ng/assay": ("mass_per_assay", 1e-9),
    # Cell concentration / count
    "cells/mL": ("cell_conc", 1.0),
    "cells/ml": ("cell_conc", 1.0),
    "cells/L": ("cell_conc", 1e-3),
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
    "uL/min": ("flow", 1e-6 / 60.0),
    "ul/min": ("flow", 1e-6 / 60.0),
    "mL/min": ("flow", 1e-3 / 60.0),
    "ml/min": ("flow", 1e-3 / 60.0),
    "uL/s": ("flow", 1e-6),
    "ul/s": ("flow", 1e-6),
    # Specific activity -> Ci/mmol
    "Ci/mmol": ("spec_act", 1.0),
    "ci/mmol": ("spec_act", 1.0),
    "mCi/mmol": ("spec_act", 1e-3),
    "GBq/mmol": ("spec_act", 1.0 / 37.0),
    "TBq/mmol": ("spec_act", 1000.0 / 37.0),
    # Assay window readouts (FPA)
    "mP": ("fp_mp", 1.0),
    "mA": ("fp_ma", 1.0),
    "r": ("fp_r", 1.0),
    # Direct named units
    "RU": ("ru", 1.0),
    "ru": ("ru", 1.0),
    "rpm": ("rpm", 1.0),
    "degC": ("temp", 1.0),
    "°C": ("temp", 1.0),
    "C": ("temp", 1.0),
    "K": ("temp_k", 1.0),
    "1": ("dimless", 1.0),
}

_UNIT_TOKENS_ORDERED = sorted(
    [k for k in _UNIT_DIMS if k != "1"],
    key=len,
    reverse=True,
)
_UNIT_ALT_RE = "|".join(re.escape(u) for u in _UNIT_TOKENS_ORDERED)

# Regexes for explicit unit-tagged values and ranges
_QUANT_RANGE_RE = re.compile(
    rf"({_NUM_RE})\s*({_UNIT_ALT_RE})?\s*(?:to|–|—|-|~|\.\.)\s*({_NUM_RE})\s*({_UNIT_ALT_RE})(?![A-Za-z/])"
)
_QUANT_SINGLE_RE = re.compile(rf"({_NUM_RE})\s*({_UNIT_ALT_RE})(?![A-Za-z/])")
_BARE_RANGE_RE = re.compile(rf"({_NUM_RE})\s*(?:to|–|—|-|~|\.\.)\s*({_NUM_RE})", re.IGNORECASE)
_PM_RE = re.compile(rf"({_NUM_RE})\s*(?:±|\+/-)\s*({_NUM_RE})\s*({_UNIT_ALT_RE})?(?![A-Za-z/])")
_SINGLE_RE = re.compile(rf"({_NUM_RE})")

# Dilution series patterns (e.g. "9-step, 2-fold, top 0.02 uM" or "10-point, half-log dilution, top 50 uM")
_STEPS_RE = re.compile(r"\b(\d+)\s*[- ]?(?:step|steps|point|points|concentrations?|dilutions?)\b", re.IGNORECASE)
_FOLD_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*[- ]?fold\b", re.IGNORECASE)
_HALFLOG_RE = re.compile(r"\bhalf[- ]?log\b", re.IGNORECASE)
_TOP_QUANT_RE = re.compile(
    rf"\b(?:top|highest|max(?:imum)?|up\s+to|starting\s+at)\s*(?:of\s*)?({_NUM_RE})\s*({_UNIT_ALT_RE})(?![A-Za-z/])",
    re.IGNORECASE,
)

_REPLICATE_WORDS = {
    "singlicate": 1.0,
    "single": 1.0,
    "duplicate": 2.0,
    "duplicates": 2.0,
    "triplicate": 3.0,
    "triplicates": 3.0,
    "quadruplicate": 4.0,
    "quadruplicates": 4.0,
}


def _clean_text(text: str) -> str:
    s = text.strip().replace("μ", "u").replace("µ", "u")
    # Remove thousands commas inside integers (e.g. "100,000" -> "100000")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    # Normalize "ug protein/tube" spacing
    s = re.sub(r"\s+", " ", s)
    return s


def _lookup_unit(u: str | None) -> tuple[str, float] | None:
    if u is None:
        return None
    u_c = u.strip().replace("μ", "u").replace("µ", "u")
    if u_c in _UNIT_DIMS:
        return _UNIT_DIMS[u_c]
    # Case-insensitive fallback ONLY for non-ambiguous units (never confuse nm with nM)
    if u_c.lower() == "nm":
        return None
    for k, v in _UNIT_DIMS.items():
        if k.lower() == u_c.lower() and k not in ("nm", "nM", "M", "m", "r", "C", "K", "L", "g", "s", "h"):
            return v
    return None


def _convert_value(val: float, src_unit: str | None, target_unit: str, require_unit_match: bool = False) -> float | None:
    t_info = _lookup_unit(target_unit)
    if t_info is None:
        return val
    t_dim, t_fac = t_info

    if src_unit is None:
        if require_unit_match:
            return None
        return val

    s_info = _lookup_unit(src_unit)
    if s_info is None:
        return None if require_unit_match else val
    s_dim, s_fac = s_info

    if t_dim == "temp" and s_dim == "temp_k":
        return val - 273.15
    if s_dim == t_dim:
        return val * (s_fac / t_fac)
    if t_dim == "dimless":
        return val
    return None


def _parse_dilution_series(text: str, target_unit: str) -> tuple[float, float] | None:
    """Parse dilution-series descriptions such as:
      - '9-step, 2-fold, top 0.02 uM'
      - '10-point, half-log dilution, top 50 uM'
      - '12 concentrations, 3-fold serial dilution' (no concentration -> returns (nan, nan))
    """
    has_dilution_cue = bool(
        re.search(r"\b(?:serial\s+dilution|dilution|fold|half[- ]?log|-step|-point|concentrations?)\b", text, re.IGNORECASE)
    )
    if not has_dilution_cue:
        return None

    m_top = _TOP_QUANT_RE.search(text)
    if not m_top:
        # Check if any unit-tagged concentration exists at all; if NOT, it's count-only ("12 concentrations, 3-fold")
        m_any = _QUANT_SINGLE_RE.search(text)
        if not m_any:
            return (math.nan, math.nan)
        top_val_raw, top_unit = float(m_any.group(1)), m_any.group(2)
    else:
        top_val_raw, top_unit = float(m_top.group(1)), m_top.group(2)

    top_conv = _convert_value(top_val_raw, top_unit, target_unit, require_unit_match=True)
    if top_conv is None or not math.isfinite(top_conv) or top_conv <= 0.0:
        return (math.nan, math.nan)

    m_steps = _STEPS_RE.search(text)
    n_steps = int(m_steps.group(1)) if m_steps else None
    fold: float | None = None
    if _HALFLOG_RE.search(text):
        fold = math.sqrt(10.0)
    else:
        m_fold = _FOLD_RE.search(text)
        if m_fold:
            fold = float(m_fold.group(1))

    if n_steps and n_steps >= 2 and fold and fold > 1.0:
        lo_conv = top_conv / (fold ** (n_steps - 1))
        return (min(lo_conv, top_conv), max(lo_conv, top_conv))
    return (top_conv, top_conv)


def parse_range_and_unit(
    raw: Any,
    target_unit: str,
    require_unit_match: bool = False,
) -> tuple[float, float]:
    """Parse a raw scalar, range, dilution string, or dict into `(lower, upper)` in `target_unit`."""
    if is_null_value(raw):
        return (math.nan, math.nan)

    if isinstance(raw, (int, float)):
        if require_unit_match:
            return (math.nan, math.nan)
        v = float(raw)
        return (v, v) if math.isfinite(v) else (math.nan, math.nan)

    if isinstance(raw, dict):
        if "value" in raw:
            sub_unit = raw.get("unit")
            lo, hi = parse_range_and_unit(raw["value"], target_unit, require_unit_match=False)
            if sub_unit:
                c_lo = _convert_value(lo, str(sub_unit), target_unit, require_unit_match=require_unit_match) if math.isfinite(lo) else None
                c_hi = _convert_value(hi, str(sub_unit), target_unit, require_unit_match=require_unit_match) if math.isfinite(hi) else None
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
            c_lo = _convert_value(lo, str(sub_unit) if sub_unit else None, target_unit, require_unit_match=require_unit_match)
            c_hi = _convert_value(hi, str(sub_unit) if sub_unit else None, target_unit, require_unit_match=require_unit_match)
            if c_lo is None or c_hi is None:
                return (math.nan, math.nan)
            return (min(c_lo, c_hi), max(c_lo, c_hi))
        return (math.nan, math.nan)

    text = _clean_text(str(raw))
    low_t = text.lower()
    if not text or low_t in ("not_reported", "not specified", "none", "null", "n/a"):
        return (math.nan, math.nan)

    t_info = _lookup_unit(target_unit)
    t_dim = t_info[0] if t_info else "dimless"

    # Qualitative temperatures
    if t_dim == "temp":
        if low_t in ("room temperature", "ambient temperature", "rt"):
            return (22.0, 25.0)
        if low_t in ("on ice", "ice-cold", "ice"):
            return (0.0, 0.0)

    # Word-form replicates ("Duplicate", "Triplicate", etc.)
    if t_dim == "dimless" and low_t in _REPLICATE_WORDS:
        v = _REPLICATE_WORDS[low_t]
        return (v, v)

    # 1. Explicit unit-tagged range (e.g., "0.0001-10 uM", "5-0.0195 uM", "10 nM - 10 uM")
    m_qr = _QUANT_RANGE_RE.search(text)
    if m_qr:
        a, ua, b, ub = float(m_qr.group(1)), m_qr.group(2), float(m_qr.group(3)), m_qr.group(4)
        ua = ua or ub
        ca = _convert_value(a, ua, target_unit, require_unit_match=True)
        cb = _convert_value(b, ub, target_unit, require_unit_match=True)
        if ca is not None and cb is not None and math.isfinite(ca) and math.isfinite(cb):
            return (min(ca, cb), max(ca, cb))
        if require_unit_match:
            return (math.nan, math.nan)

    # 2. Dilution-series specifications (only for molarity / concentration fields)
    if t_dim in ("molar", "mass_conc"):
        dil = _parse_dilution_series(text, target_unit)
        if dil is not None:
            return dil

    # 3. +/- scalar with optional unit
    m_pm = _PM_RE.search(text)
    if m_pm:
        v = float(m_pm.group(1))
        u = m_pm.group(3)
        cv = _convert_value(v, u, target_unit, require_unit_match=require_unit_match)
        return (cv, cv) if cv is not None and math.isfinite(cv) else (math.nan, math.nan)

    # 4. Unit-tagged single value (e.g., "50 ug/well", "20 ug protein/tube", "100000 cells/well", "Single point at 10 uM")
    for m_qs in _QUANT_SINGLE_RE.finditer(text):
        v, u = float(m_qs.group(1)), m_qs.group(2)
        cv = _convert_value(v, u, target_unit, require_unit_match=True)
        if cv is not None and math.isfinite(cv):
            return (cv, cv)

    if require_unit_match:
        return (math.nan, math.nan)

    # 5. Bare numeric range (e.g., "6000-8000", "30-60", "20-25") — only if no incompatible unit token present
    m_br = _BARE_RANGE_RE.search(text)
    if m_br:
        a, b = float(m_br.group(1)), float(m_br.group(2))
        if math.isfinite(a) and math.isfinite(b):
            return (min(a, b), max(a, b))

    # 6. Bare numeric scalar (e.g., "~4900", "7.4", "485", ">=3")
    m_s = _SINGLE_RE.search(text)
    if m_s:
        v = float(m_s.group(1))
        return (v, v) if math.isfinite(v) else (math.nan, math.nan)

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
