#!/usr/bin/env python3
"""Train Full, Molecular (Mol.), or Protocol (Prot.) models across benchmark splits.

Faithfully implements the training protocol described in Section 4.1 & Table S8:
  - Train-split-only numeric standardization (`TrainScaler`) saved per split.
  - For `full` and `mol`:
      * AdamW (weight decay 0.01 applied strictly to weight matrices) + plain SGD
        (lr=0.05) on the scalar output bias.
      * 150-step bias warm-up updating only the output bias before joint optimization.
      * 1-epoch exponential moving average (EMA, decay = exp(-1 / steps_per_epoch))
        evaluated 4 times per epoch on the validation split.
      * Token dropout (0.3) during `full` training; `mol` masks all protocol tokens.
  - For `prot` (ProtocolBaseline):
      * AdamW (lr=3e-4, weight decay 0.01), evaluated once per epoch on validation MSE.
  - Early stopping on validation MSE; saves `best.pt`, `normalizer.json`, `metrics.json`,
    and `test_predictions.csv` under `<out-dir>/<variant>/seed_<s>/`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from evaluation.metrics import compute_all_metrics
from features.parse_numeric import TrainScaler
from models.assay_aware import AssayAwareModel
from models.protocol_baseline import ProtocolBaseline


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_adamw_param_groups(
    model: AssayAwareModel,
    bias_param: nn.Parameter,
    lr: float,
    mol_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with weight decay on 2D+ weight matrices only
    and a separate learning rate (`mol_lr`) for `molecular_head` (Table S8)."""
    mol_decay, mol_no_decay = [], []
    other_decay, other_no_decay = [], []
    bias_id = id(bias_param)
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) == bias_id:
            continue
        is_mol = name.startswith("molecular_head.")
        use_decay = param.ndim >= 2 and "emb" not in name.lower()
        if is_mol and use_decay:
            mol_decay.append(param)
        elif is_mol:
            mol_no_decay.append(param)
        elif use_decay:
            other_decay.append(param)
        else:
            other_no_decay.append(param)
    groups = []
    if mol_decay:
        groups.append({"params": mol_decay, "lr": mol_lr, "weight_decay": weight_decay})
    if mol_no_decay:
        groups.append({"params": mol_no_decay, "lr": mol_lr, "weight_decay": 0.0})
    if other_decay:
        groups.append({"params": other_decay, "lr": lr, "weight_decay": weight_decay})
    if other_no_decay:
        groups.append({"params": other_no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


class ExponentialMovingAverage:
    """Parameter-level EMA matching `decay = exp(-1 / (ema_epochs * steps_per_epoch))`."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    def reset_from(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            self.shadow[k].copy_(v.detach())

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def copy_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        return backup


@torch.no_grad()
def predict_assay_aware(
    model: AssayAwareModel,
    g: np.ndarray,
    ep: np.ndarray,
    z: np.ndarray,
    nm: np.ndarray,
    text_idx: np.ndarray,
    text_vectors: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    mol_only: bool = False,
) -> np.ndarray:
    model.eval()
    preds = np.empty(len(g), dtype=np.float32)
    for start in range(0, len(g), batch_size):
        sl = slice(start, start + batch_size)
        tidx = text_idx[sl]
        tvec = text_vectors[tidx]
        tm = tidx > 0
        out = model(
            g=torch.from_numpy(g[sl]).to(device),
            endpoint_id=torch.from_numpy(ep[sl]).to(device),
            z=torch.from_numpy(z[sl]).to(device),
            nm=torch.from_numpy(nm[sl]).to(device),
            text=torch.from_numpy(tvec).to(device),
            tm=torch.from_numpy(tm).to(device),
            token_dropout=0.0,
            mol_only=mol_only,
        )
        preds[sl] = out.cpu().numpy()
    return preds


@torch.no_grad()
def predict_protocol_baseline(
    model: ProtocolBaseline,
    whole_idx: np.ndarray,
    ep: np.ndarray,
    text_vectors: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    preds = np.empty(len(whole_idx), dtype=np.float32)
    for start in range(0, len(whole_idx), batch_size):
        sl = slice(start, start + batch_size)
        x = torch.from_numpy(text_vectors[whole_idx[sl]]).to(device)
        e = torch.from_numpy(ep[sl]).to(device)
        preds[sl] = model(x, e).cpu().numpy()
    return preds


def train_assay_aware_split(
    cfg: dict[str, Any],
    variant: str,
    split_seed: int,
    train_seed: int,
    data: dict[str, Any],
    sp: dict[str, np.ndarray],
    out_seed_dir: Path,
    device: torch.device,
    max_epochs_override: int | None = None,
    token_dropout_override: float | None = None,
) -> dict[str, Any]:
    seed_everything(train_seed)
    tr_idx, va_idx, te_idx = sp["train"], sp["valid"], sp["test"]
    mol_only = variant == "mol"

    # Fit train-only numeric scaler
    scaler = TrainScaler(data["slot_specs"]).fit(data["raw_numeric"][tr_idx])
    z_tr, nm_tr = scaler.transform(data["raw_numeric"][tr_idx])
    z_va, nm_va = scaler.transform(data["raw_numeric"][va_idx])
    z_te, nm_te = scaler.transform(data["raw_numeric"][te_idx])

    g = data["g"]
    ep = data["endpoint_id"]
    y = data["y"]
    tidx = data["text_idx"]
    tvec = data["text_vectors"]

    model = AssayAwareModel.from_config(
        cfg,
        n_numeric=z_tr.shape[1],
        n_text=tidx.shape[1],
        g_dim=g.shape[1],
        text_dim=tvec.shape[1],
    ).to(device)

    tcfg = cfg.get("training", {})
    lr = float(tcfg.get("lr", 1e-4))
    mol_lr = float(tcfg.get("mol_lr", lr))
    wd = float(tcfg.get("weight_decay", 0.01))
    batch_size = int(tcfg.get("batch_size", 64))
    max_epochs = int(max_epochs_override if max_epochs_override is not None else tcfg.get("max_epochs", 100))
    patience = int(tcfg.get("patience", 20))
    evals_per_epoch = int(tcfg.get("evals_per_epoch", 4))
    ema_epochs = float(tcfg.get("ema_epochs", 1.0))
    if mol_only:
        token_dropout = 0.0
    elif token_dropout_override is not None:
        token_dropout = float(token_dropout_override)
    elif data.get("oneliner_mode", False):
        # Table S11: one-liner baseline has a single active text token, trained with token_dropout=0.0
        token_dropout = 0.0
    else:
        token_dropout = float(tcfg.get("token_dropout", 0.3))
    bias_lr = float(tcfg.get("bias_lr", 0.05))
    bias_warmup = int(tcfg.get("bias_warmup_steps", 150))

    bias_param = model.output_bias_parameter()
    param_groups = _build_adamw_param_groups(model, bias_param, lr=lr, mol_lr=mol_lr, weight_decay=wd)
    opt_main = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999))
    opt_bias = torch.optim.SGD([bias_param], lr=bias_lr)

    n_tr = len(tr_idx)
    steps_per_epoch = max(1, math.ceil(n_tr / batch_size))
    ema_decay = math.exp(-1.0 / max(1.0, ema_epochs * steps_per_epoch))
    ema = ExponentialMovingAverage(model, decay=ema_decay)
    eval_every = max(1, steps_per_epoch // max(1, evals_per_epoch))

    best_val_mse = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_no_improve = 0
    global_step = 0
    rng = np.random.default_rng(train_seed)

    g_tr, ep_tr, y_tr, tidx_tr = g[tr_idx], ep[tr_idx], y[tr_idx], tidx[tr_idx]
    g_va, ep_va, y_va, tidx_va = g[va_idx], ep[va_idx], y[va_idx], tidx[va_idx]
    g_te, ep_te, y_te, tidx_te = g[te_idx], ep[te_idx], y[te_idx], tidx[te_idx]

    for epoch in range(1, max_epochs + 1):
        perm = rng.permutation(n_tr)
        improved_this_epoch = False

        for step_in_epoch, start in enumerate(range(0, n_tr, batch_size), start=1):
            b = perm[start : start + batch_size]
            model.train()
            opt_main.zero_grad(set_to_none=True)
            opt_bias.zero_grad(set_to_none=True)

            b_tidx = tidx_tr[b]
            pred = model(
                g=torch.from_numpy(g_tr[b]).to(device),
                endpoint_id=torch.from_numpy(ep_tr[b]).to(device),
                z=torch.from_numpy(z_tr[b]).to(device),
                nm=torch.from_numpy(nm_tr[b]).to(device),
                text=torch.from_numpy(tvec[b_tidx]).to(device),
                tm=torch.from_numpy(b_tidx > 0).to(device),
                token_dropout=token_dropout,
                mol_only=mol_only,
            )
            loss = F.mse_loss(pred, torch.from_numpy(y_tr[b]).to(device))
            loss.backward()

            global_step += 1
            if global_step <= bias_warmup:
                opt_bias.step()
                if global_step == bias_warmup:
                    ema.reset_from(model)
            else:
                opt_main.step()
                opt_bias.step()
                ema.update(model)

            is_eval_step = (step_in_epoch % eval_every == 0) or (start + batch_size >= n_tr)
            if is_eval_step and global_step >= bias_warmup:
                backup = ema.copy_to(model)
                va_pred = predict_assay_aware(model, g_va, ep_va, z_va, nm_va, tidx_va, tvec, device, mol_only=mol_only)
                va_mse = float(np.mean((y_va - va_pred) ** 2))
                if va_mse < best_val_mse:
                    best_val_mse = va_mse
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_epoch = epoch
                    improved_this_epoch = True
                model.load_state_dict(backup, strict=True)

        if improved_this_epoch:
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience and global_step > bias_warmup:
                break

    if best_state is None:
        if global_step < bias_warmup:
            ema.reset_from(model)
        best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
    model.load_state_dict(best_state, strict=True)

    va_pred = predict_assay_aware(model, g_va, ep_va, z_va, nm_va, tidx_va, tvec, device, mol_only=mol_only)
    te_pred = predict_assay_aware(model, g_te, ep_te, z_te, nm_te, tidx_te, tvec, device, mol_only=mol_only)

    out_seed_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "variant": variant,
            "assay": cfg["assay"],
            "split_seed": split_seed,
            "train_seed": train_seed,
            "best_epoch": best_epoch,
            "best_val_mse": best_val_mse,
            "model_state_dict": best_state,
            "n_numeric": int(z_tr.shape[1]),
            "n_text": int(tidx.shape[1]),
            "g_dim": int(g.shape[1]),
            "text_dim": int(tvec.shape[1]),
        },
        out_seed_dir / "best.pt",
    )
    (out_seed_dir / "normalizer.json").write_text(json.dumps(scaler.to_dict(), indent=2), encoding="utf-8")

    pd.DataFrame({
        "rid": data["rid"][te_idx],
        "pmid": data["pmid"][te_idx],
        "y": y_te,
        "yhat": te_pred,
    }).to_csv(out_seed_dir / "test_predictions.csv", index=False)

    metrics = {
        "assay": cfg["assay"],
        "variant": variant,
        "split_seed": split_seed,
        "train_seed": train_seed,
        "best_epoch": best_epoch,
        "valid": compute_all_metrics(y_va, va_pred),
        "test": compute_all_metrics(y_te, te_pred),
    }
    (out_seed_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def train_protocol_split(
    cfg: dict[str, Any],
    split_seed: int,
    train_seed: int,
    data: dict[str, Any],
    sp: dict[str, np.ndarray],
    out_seed_dir: Path,
    device: torch.device,
    max_epochs_override: int | None = None,
) -> dict[str, Any]:
    seed_everything(train_seed)
    tr_idx, va_idx, te_idx = sp["train"], sp["valid"], sp["test"]
    tvec = data["text_vectors"]
    widx = data["whole_text_idx"]
    ep = data["endpoint_id"]
    y = data["y"]

    model = ProtocolBaseline.from_config(cfg, text_dim=tvec.shape[1]).to(device)
    pcfg = cfg.get("protocol_baseline", {})
    lr = float(pcfg.get("lr", 3e-4))
    wd = float(pcfg.get("weight_decay", 0.01))
    batch_size = int(pcfg.get("batch_size", 64))
    max_epochs = int(max_epochs_override if max_epochs_override is not None else pcfg.get("max_epochs", 100))
    patience = int(pcfg.get("patience", 20))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_val_mse = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve = 0
    rng = np.random.default_rng(train_seed)

    w_tr, ep_tr, y_tr = widx[tr_idx], ep[tr_idx], y[tr_idx]
    w_va, ep_va, y_va = widx[va_idx], ep[va_idx], y[va_idx]
    w_te, ep_te, y_te = widx[te_idx], ep[te_idx], y[te_idx]

    for epoch in range(1, max_epochs + 1):
        perm = rng.permutation(len(tr_idx))
        model.train()
        for start in range(0, len(tr_idx), batch_size):
            b = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(torch.from_numpy(tvec[w_tr[b]]).to(device), torch.from_numpy(ep_tr[b]).to(device))
            loss = F.mse_loss(pred, torch.from_numpy(y_tr[b]).to(device))
            loss.backward()
            opt.step()

        va_pred = predict_protocol_baseline(model, w_va, ep_va, tvec, device)
        va_mse = float(np.mean((y_va - va_pred) ** 2))
        if va_mse < best_val_mse:
            best_val_mse = va_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state, strict=True)
    va_pred = predict_protocol_baseline(model, w_va, ep_va, tvec, device)
    te_pred = predict_protocol_baseline(model, w_te, ep_te, tvec, device)

    out_seed_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "variant": "prot",
            "assay": cfg["assay"],
            "split_seed": split_seed,
            "train_seed": train_seed,
            "best_epoch": best_epoch,
            "best_val_mse": best_val_mse,
            "model_state_dict": best_state,
            "text_dim": int(tvec.shape[1]),
        },
        out_seed_dir / "best.pt",
    )
    pd.DataFrame({
        "rid": data["rid"][te_idx],
        "pmid": data["pmid"][te_idx],
        "y": y_te,
        "yhat": te_pred,
    }).to_csv(out_seed_dir / "test_predictions.csv", index=False)

    metrics = {
        "assay": cfg["assay"],
        "variant": "prot",
        "split_seed": split_seed,
        "train_seed": train_seed,
        "best_epoch": best_epoch,
        "valid": compute_all_metrics(y_va, va_pred),
        "test": compute_all_metrics(y_te, te_pred),
    }
    (out_seed_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_dataset_bundle(data_dir: Path, need_boltz2: bool = True) -> dict[str, Any]:
    arr = np.load(data_dir / "arrays.npz", allow_pickle=True)
    schema = json.loads((data_dir / "feature_schema.json").read_text(encoding="utf-8"))
    bundle: dict[str, Any] = {
        "rid": arr["rid"].astype(str),
        "pmid": arr["pmid"].astype(str),
        "y": arr["y"].astype(np.float32),
        "endpoint_id": arr["endpoint_id"].astype(np.int64),
        "raw_numeric": arr["raw_numeric"],
        "text_idx": arr["text_idx"].astype(np.int32),
        "whole_text_idx": arr["whole_text_idx"].astype(np.int32),
        "text_vectors": np.load(data_dir / "text_vectors.npy").astype(np.float32),
        "slot_specs": schema["numeric_slot_specs"],
        "oneliner_mode": bool(schema.get("oneliner_mode", False)),
    }
    if need_boltz2:
        bundle["g"] = np.load(data_dir / "boltz2_g.npy").astype(np.float32)
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--variant", choices=["full", "mol", "prot"], default="full")
    ap.add_argument("--strategy", choices=["paper_protein", "paper", "random"], default="paper_protein")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--train-seed-offset", type=int, default=0, help="Offset added to split seed for model init (Table S9)")
    ap.add_argument("--token-dropout", type=float, default=None, help="Override token_dropout (defaults to 0.0 in oneliner mode, else YAML config)")
    ap.add_argument("--max-epochs", type=int, default=None, help="Optional override of max_epochs from YAML config")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assay = cfg["assay"]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = load_dataset_bundle(args.data_dir, need_boltz2=(args.variant != "prot"))

    suffix = "" if args.strategy == "paper_protein" else f"_{args.strategy}"
    all_test: list[dict[str, float]] = []

    for s in args.seeds:
        split_path = args.splits_dir / f"{assay}{suffix}_seed{s}.npz"
        sp = np.load(split_path)
        seed_dir = args.out_dir / args.variant / f"seed_{s}"
        train_seed = s + args.train_seed_offset

        if args.variant == "prot":
            m = train_protocol_split(cfg, s, train_seed, data, sp, seed_dir, device, args.max_epochs)
        else:
            m = train_assay_aware_split(
                cfg, args.variant, s, train_seed, data, sp, seed_dir, device, args.max_epochs, args.token_dropout
            )
        all_test.append(m["test"])
        t = m["test"]
        print(
            f"[{assay.upper()} | {args.variant:4s} | seed {s}] "
            f"best_ep={m['best_epoch']:3d} | "
            f"test MSE={t['mse']:.4f}, Rp={t['rp']:.4f}, c-index={t['cindex']:.4f}"
        )

    print(
        f"\n=== {assay.upper()} ({args.variant}) across {len(all_test)} splits ===\n"
        f"MSE:     {np.mean([x['mse'] for x in all_test]):.4f} ± {np.std([x['mse'] for x in all_test]):.4f}\n"
        f"Rp:      {np.mean([x['rp'] for x in all_test]):.4f} ± {np.std([x['rp'] for x in all_test]):.4f}\n"
        f"c-index: {np.mean([x['cindex'] for x in all_test]):.4f} ± {np.std([x['cindex'] for x in all_test]):.4f}"
    )


if __name__ == "__main__":
    main()
