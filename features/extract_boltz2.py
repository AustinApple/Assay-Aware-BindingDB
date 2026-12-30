#!/usr/bin/env python3
"""Prepare Boltz-2 inputs, extract frozen 128-d `g` representations, and align `boltz2_g.npy`.

In the Assay-Aware BindingDB framework (Section 4.1), each protein–ligand complex is
represented by the frozen 128-dimensional pair-pooled embedding `g` taken immediately
before the final affinity output MLP (`AffinityModule.affinity_heads.affinity_out_mlp`)
in Boltz-2 (https://github.com/jwohlwend/boltz).

This script supports three modes:
  1. `--mode prepare`:
       Writes one Boltz-2 YAML specification (`rid_<id>.yaml`) per record in `cohort.csv`
       containing the protein sequence, ligand SMILES, and `affinity` property.
  2. `--mode extract`:
       Loads Boltz-2's pretrained `AffinityModule` weights from `boltz2_aff.ckpt`,
       attaches a PyTorch `register_forward_pre_hook` to `affinity_heads.affinity_out_mlp`,
       runs forward passes over saved `affinity_input_<id>.npz` files (produced by saving
       `s_inputs`, `z_affinity`, `coords_affinity`, `token_to_rep_atom`, `token_pad_mask`,
       `mol_type`, and `affinity_token_mask` before Boltz-2's affinity head), and writes
       per-record `g_<id>.npz` files containing the frozen 128-d `g` vector(s).
       (You can also import `capture_g_pre_hook` and attach it directly to a live
       `Boltz2` model's `affinity_module` / `affinity_module1` / `affinity_module2`
       during `boltz predict` without saving intermediate inputs to disk.)
  3. `--mode collect`:
       Aligns per-record `g_<id>.npz` / `rid_<id>.npy` files row-for-row with `cohort.csv`
       into `boltz2_g.npy` (`float32 [N, 128]`), averaging across ensemble modules
       (`affinity_module1`, `affinity_module2`) when `--npz-key mean` (default).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def prepare_boltz2_inputs(cohort_csv: Path, records_jsonl: Path, yaml_dir: Path) -> None:
    """Write Boltz-2 YAML input files for every complex in `cohort.csv`."""
    cohort = pd.read_csv(cohort_csv, dtype={"rid": str})
    seq_by_rid: dict[str, str] = {}
    with records_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            seq_by_rid[str(int(r["reactant_set_id"]))] = (r.get("sequence") or "").strip()

    yaml_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for row in cohort.itertuples(index=False):
        rid = str(row.rid)
        seq = seq_by_rid.get(rid, "")
        smi = str(row.smiles).strip()
        if not seq or not smi:
            continue
        spec = {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": seq}},
                {"ligand": {"id": "B", "smiles": smi}},
            ],
            "properties": [{"affinity": {"binder": "B"}}],
        }
        (yaml_dir / f"rid_{rid}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        written += 1
    print(f"[extract_boltz2] Wrote {written:,} Boltz-2 YAML input files to {yaml_dir}")


def load_boltz2_affinity_modules(checkpoint_path: Path) -> dict[str, Any]:
    """Load Boltz-2 `AffinityModule`(s) from `boltz2_aff.ckpt`."""
    import torch
    from boltz.model.modules.affinity import AffinityModule

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    hparams = ckpt["hyper_parameters"]

    if hparams.get("affinity_ensemble", False):
        args_map = {
            "affinity_module1": hparams["affinity_model_args1"],
            "affinity_module2": hparams["affinity_model_args2"],
        }
    else:
        args_map = {"affinity_module": hparams["affinity_model_args"]}

    token_s = hparams["token_s"]
    token_z = hparams["token_z"]
    modules: dict[str, Any] = {}
    for prefix, mod_args in args_map.items():
        sub_sd = {k[len(prefix) + 1 :]: v for k, v in state_dict.items() if k.startswith(prefix + ".")}
        if not sub_sd:
            continue
        clean_args = {k: v for k, v in mod_args.items() if k != "use_cross_transformer"}
        mod = AffinityModule(token_s=token_s, token_z=token_z, **clean_args)
        mod.load_state_dict(sub_sd, strict=True)
        mod.eval()
        modules[prefix] = mod
    return modules


def capture_g_from_affinity_module(module: Any, inputs: dict[str, Any]) -> np.ndarray:
    """Run one Boltz-2 `AffinityModule` and capture its 128-d pooled `g` via forward pre-hook."""
    import torch

    captured: list[torch.Tensor] = []

    def _pre_hook(_mod, hook_args):
        (g,) = hook_args
        captured.append(g.detach().cpu())

    handle = module.affinity_heads.affinity_out_mlp.register_forward_pre_hook(_pre_hook)
    try:
        with torch.no_grad():
            module(
                s_inputs=inputs["s_inputs"],
                z=inputs["z"],
                x_pred=inputs["x_pred"],
                feats=inputs["feats"],
                multiplicity=1,
                use_kernels=False,
            )
    finally:
        handle.remove()

    if not captured:
        raise RuntimeError("Forward pre-hook on affinity_heads.affinity_out_mlp did not fire")
    return captured[0].numpy()


def extract_g_from_saved_inputs(
    boltz_results_dir: Path,
    checkpoint_path: Path,
    out_dir: Path | None = None,
    device_str: str | None = None,
    override: bool = False,
) -> None:
    """Extract frozen 128-d `g` tensors from saved `affinity_module_inputs` `.npz` files."""
    import torch

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    inputs_root = boltz_results_dir / "processed" / "affinity_module_inputs"
    g_root = out_dir or (boltz_results_dir / "processed" / "g")
    g_root.mkdir(parents=True, exist_ok=True)
    if not inputs_root.exists():
        raise FileNotFoundError(f"Affinity inputs directory not found: {inputs_root}")

    modules = load_boltz2_affinity_modules(checkpoint_path)
    for mod in modules.values():
        mod.to(device)
    print(f"[extract_boltz2] Loaded modules {list(modules.keys())} from {checkpoint_path}")

    npz_files = sorted(inputs_root.glob("**/affinity_input_*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No affinity_input_*.npz files found under {inputs_root}")

    for npz_path in npz_files:
        stem = npz_path.stem.removeprefix("affinity_input_")
        out_path = g_root / f"g_{stem}.npz"
        if out_path.exists() and not override:
            continue
        with np.load(npz_path) as npz:
            inputs = {
                "s_inputs": torch.from_numpy(npz["s_inputs"]).to(device),
                "z": torch.from_numpy(npz["z_affinity"]).to(device),
                "x_pred": torch.from_numpy(npz["coords_affinity"]).to(device),
                "feats": {
                    "token_to_rep_atom": torch.from_numpy(npz["token_to_rep_atom"]).to(device),
                    "token_pad_mask": torch.from_numpy(npz["token_pad_mask"]).to(device),
                    "mol_type": torch.from_numpy(npz["mol_type"]).to(device),
                    "affinity_token_mask": torch.from_numpy(npz["affinity_token_mask"]).to(device),
                },
            }
        g_by_mod = {name: capture_g_from_affinity_module(mod, inputs) for name, mod in modules.items()}
        np.savez_compressed(out_path, **g_by_mod)
    print(f"[extract_boltz2] Extracted {len(npz_files):,} `g` files into {g_root}")


def _extract_vec_from_npz(z: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    if key != "mean" and key in z.files:
        return z[key].astype(np.float32).reshape(-1)
    if key == "mean":
        mod_keys = [k for k in ("affinity_module1", "affinity_module2", "affinity_module") if k in z.files]
        if mod_keys:
            return np.mean([z[k].astype(np.float32).reshape(-1) for k in mod_keys], axis=0).astype(np.float32)
        if "g" in z.files:
            return z["g"].astype(np.float32).reshape(-1)
    raise KeyError(f"Key '{key}' not found in {z.files}")


def collect_embeddings(
    cohort_csv: Path,
    embed_dir: Path,
    out_npy: Path,
    dim: int = 128,
    key: str = "mean",
) -> None:
    """Align per-record Boltz-2 `g` vectors (`g_rid_<id>.npz`, `rid_<id>.npy`, etc.) with `cohort.csv`."""
    cohort = pd.read_csv(cohort_csv, dtype={"rid": str})
    n = len(cohort)
    mat = np.zeros((n, dim), dtype=np.float32)
    missing: list[str] = []

    for i, rid in enumerate(cohort["rid"]):
        candidates = [
            embed_dir / f"g_rid_{rid}.npz",
            embed_dir / f"g_{rid}.npz",
            embed_dir / f"rid_{rid}" / f"g_rid_{rid}.npz",
            embed_dir / f"{rid}" / f"g_{rid}.npz",
            embed_dir / f"rid_{rid}.npy",
            embed_dir / f"{rid}.npy",
            embed_dir / f"rid_{rid}.npz",
            embed_dir / f"{rid}.npz",
        ]
        found = next((p for p in candidates if p.exists()), None)
        if found is None:
            missing.append(str(rid))
            continue
        if found.suffix == ".npy":
            vec = np.load(found).astype(np.float32).reshape(-1)
        else:
            with np.load(found) as z:
                vec = _extract_vec_from_npz(z, key)
        if vec.shape[0] != dim:
            raise ValueError(f"Expected {dim}-d vector for rid={rid}, got shape {vec.shape}")
        mat[i] = vec

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} / {n} Boltz-2 embeddings in {embed_dir} (first 5: {missing[:5]})"
        )

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, mat)
    print(f"[extract_boltz2] Saved aligned Boltz-2 embeddings {mat.shape} to {out_npy}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["prepare", "extract", "collect"], required=True)
    ap.add_argument("--cohort", type=Path, default=None, help="Required for prepare and collect")
    ap.add_argument("--records", type=Path, default=None, help="Required for --mode prepare")
    ap.add_argument("--yaml-dir", type=Path, default=Path("data/boltz2_inputs"))
    ap.add_argument("--boltz-results-dir", type=Path, default=None, help="Required for --mode extract")
    ap.add_argument("--checkpoint", type=Path, default=Path("boltz2_aff.ckpt"), help="Boltz-2 affinity checkpoint")
    ap.add_argument("--embed-dir", type=Path, default=Path("data/boltz2_embeddings"))
    ap.add_argument("--out-npy", type=Path, default=Path("data/processed/boltz2_g.npy"))
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--npz-key", default="mean", help="NPZ key ('mean', 'g', 'affinity_module1', 'affinity_module2')")
    ap.add_argument("--device", default=None)
    ap.add_argument("--override", action="store_true")
    args = ap.parse_args()

    if args.mode == "prepare":
        if args.cohort is None or args.records is None:
            ap.error("--cohort and --records are required when --mode prepare")
        prepare_boltz2_inputs(args.cohort, args.records, args.yaml_dir)
    elif args.mode == "extract":
        if args.boltz_results_dir is None:
            ap.error("--boltz-results-dir is required when --mode extract")
        extract_g_from_saved_inputs(
            boltz_results_dir=args.boltz_results_dir,
            checkpoint_path=args.checkpoint,
            out_dir=args.embed_dir,
            device_str=args.device,
            override=args.override,
        )
    else:
        if args.cohort is None:
            ap.error("--cohort is required when --mode collect")
        collect_embeddings(args.cohort, args.embed_dir, args.out_npy, dim=args.dim, key=args.npz_key)


if __name__ == "__main__":
    main()
