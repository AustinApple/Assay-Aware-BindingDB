"""Cross-attention assay-conditioned binding affinity prediction model (Section 4.1).

Given a frozen 128-d Boltz-2 molecular complex embedding `g`, an endpoint identifier
(Kd / Ki / IC50), standardized numeric protocol tokens `(z, nm)`, and L2-normalized
protocol text embeddings `(text, tm)`, the model:
  1. Normalizes `g` via LayerNorm and concatenates an 8-d learned endpoint embedding
     to form the molecular query representation `u` (136-d).
  2. Projects present numeric slots (per-field MLP + field identity embedding) and
     present text embeddings (scaled by sqrt(D) + linear projection + field identity
     embedding), applies key LayerNorm, and prepends a learnable register token.
  3. Attends from molecule query `u` to the protocol token bank via pre-LN multi-head
     cross-attention (`CrossBlock`).
  4. Combines a molecular base prediction `f_mol(u)` with a zero-initialized additive
     context correction `f_ctx([u, pooled, z_masked, nm])`.

Setting `mol_only=True` masks all numeric and text tokens (retaining only the register
token) to form the matched-architecture Molecular (`Mol.`) baseline.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_mlp(
    in_dim: int,
    hidden_dims: list[int],
    out_dim: int,
    dropout: float = 0.1,
    zero_init_last: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        cur = h
    last = nn.Linear(cur, out_dim)
    if zero_init_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class CrossBlock(nn.Module):
    """Pre-LN multi-head cross-attention + GELU feed-forward block."""

    def __init__(self, width: int, heads: int = 4, ffn_mult: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln_q = nn.LayerNorm(width)
        self.ln_kv = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.ln_ffn = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * ffn_mult, width),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qn = self.ln_q(q)
        kvn = self.ln_kv(kv)
        attn_out, _ = self.attn(qn, kvn, kvn, key_padding_mask=key_padding_mask, need_weights=False)
        q = q + self.drop(attn_out)
        q = q + self.ffn(self.ln_ffn(q))
        return q


class AssayAwareModel(nn.Module):
    """Cross-attention protocol-conditioned affinity predictor (`Full` / `Mol.`)."""

    def __init__(
        self,
        g_dim: int = 128,
        text_dim: int = 4096,
        n_numeric: int = 16,
        n_text: int = 8,
        n_endpoints: int = 3,
        endpoint_dim: int = 8,
        width: int = 256,
        heads: int = 4,
        depth: int = 1,
        ffn_mult: int = 4,
        dropout: float = 0.1,
        head_hidden: int = 128,
        head_layers: int = 2,
        mol_head: str = "mlp",
        g_norm: bool = True,
        key_norm: bool = True,
        register: bool = True,
        bypass: bool = True,
        zero_init: bool = True,
        text_input: str = "scaled",
        numeric_embed: str = "mlp",
        field_std: float = 0.02,
        use_endpoint_embedding: bool = True,
    ) -> None:
        super().__init__()
        self.g_dim = g_dim
        self.text_dim = text_dim
        self.n_numeric = n_numeric
        self.n_text = n_text
        self.width = width
        self.register = register
        self.bypass = bypass
        self.text_input = text_input
        self.numeric_embed = numeric_embed
        self.use_endpoint_embedding = use_endpoint_embedding

        self.g_norm = nn.LayerNorm(g_dim) if g_norm else nn.Identity()
        if use_endpoint_embedding:
            self.endpoint_emb = nn.Embedding(n_endpoints, endpoint_dim)
            u_dim = g_dim + endpoint_dim
        else:
            self.endpoint_emb = None
            u_dim = g_dim
        self.u_dim = u_dim

        # Per-field identity embeddings across numeric and text tokens
        n_tokens = n_numeric + n_text
        self.field_emb = nn.Parameter(torch.randn(n_tokens, width) * field_std) if n_tokens > 0 else None

        # Numeric token encoder
        if n_numeric > 0:
            if numeric_embed == "mlp":
                self.num_a = nn.Parameter(torch.randn(n_numeric, width) * 0.02)
                self.num_b = nn.Parameter(torch.zeros(n_numeric, width))
                self.num_out = nn.Linear(width, width)
            elif numeric_embed == "linear":
                self.num_a = nn.Parameter(torch.randn(n_numeric, width) * 0.02)
                self.num_b = nn.Parameter(torch.zeros(n_numeric, width))
                self.num_out = None
            else:
                raise ValueError(f"Unsupported numeric_embed: {numeric_embed}")

        # Text token encoder
        if n_text > 0:
            self.text_proj = nn.Linear(text_dim, width)

        self.key_norm = nn.LayerNorm(width) if key_norm else nn.Identity()
        self.register_token = nn.Parameter(torch.zeros(1, 1, width)) if register else None

        self.query_proj = nn.Linear(u_dim, width)
        self.blocks = nn.ModuleList(
            [CrossBlock(width=width, heads=heads, ffn_mult=ffn_mult, dropout=dropout) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(width)

        # Molecular head f_mol(u)
        if mol_head == "ghead":
            # Four hidden layers of widths [136, 384, 384, 384] (Table S8 note d)
            self.molecular_head = _make_mlp(u_dim, [136, 384, 384, 384], 1, dropout=dropout, zero_init_last=False)
        elif mol_head == "mlp":
            self.molecular_head = _make_mlp(
                u_dim, [head_hidden] * head_layers, 1, dropout=dropout, zero_init_last=False
            )
        else:
            raise ValueError(f"Unsupported mol_head: {mol_head}")

        # Additive context head f_ctx([u, pooled, numeric_bypass])
        ctx_in_dim = u_dim + width + (2 * n_numeric if (bypass and n_numeric > 0) else 0)
        self.context_head = _make_mlp(
            ctx_in_dim,
            [head_hidden] * head_layers,
            1,
            dropout=dropout,
            zero_init_last=zero_init,
        )

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        n_numeric: int,
        n_text: int,
        g_dim: int = 128,
        text_dim: int = 4096,
    ) -> "AssayAwareModel":
        m = cfg.get("model", {})
        return cls(
            g_dim=g_dim,
            text_dim=text_dim,
            n_numeric=n_numeric,
            n_text=n_text,
            width=int(m.get("width", 256)),
            heads=int(m.get("heads", 4)),
            depth=int(m.get("depth", 1)),
            ffn_mult=int(m.get("ffn_mult", 4)),
            dropout=float(m.get("dropout", 0.1)),
            head_hidden=int(m.get("head_hidden", 128)),
            head_layers=int(m.get("head_layers", 2)),
            mol_head=str(m.get("mol_head", "mlp")),
            g_norm=bool(m.get("g_norm", True)),
            key_norm=bool(m.get("key_norm", True)),
            register=bool(m.get("register", True)),
            bypass=bool(m.get("bypass", True)),
            zero_init=bool(m.get("zero_init", True)),
            text_input=str(m.get("text_input", "scaled")),
            numeric_embed=str(m.get("numeric_embed", "mlp")),
            field_std=float(m.get("field_std", 0.02)),
            use_endpoint_embedding=bool(m.get("use_endpoint_embedding", True)),
        )

    def output_bias_parameter(self) -> nn.Parameter:
        """Return the scalar output bias of `molecular_head` for SGD warm-up."""
        last_linear = self.molecular_head[-1]
        assert isinstance(last_linear, nn.Linear)
        return last_linear.bias

    def forward(
        self,
        g: torch.Tensor,
        endpoint_id: torch.Tensor,
        z: torch.Tensor,
        nm: torch.Tensor,
        text: torch.Tensor,
        tm: torch.Tensor,
        token_dropout: float = 0.0,
        mol_only: bool = False,
    ) -> torch.Tensor:
        """Predict p-affinity (shape `[B]`).

        Args:
            g: `[B, g_dim]` frozen Boltz-2 molecular embedding.
            endpoint_id: `[B]` int64 endpoint index (0=Kd, 1=Ki, 2=IC50).
            z: `[B, n_numeric]` standardized numeric protocol slots.
            nm: `[B, n_numeric]` bool mask (True = present).
            text: `[B, n_text, text_dim]` L2-normalized protocol text embeddings.
            tm: `[B, n_text]` bool mask (True = present).
            token_dropout: Probability of dropping present protocol tokens during training.
            mol_only: If True, masks all protocol tokens (Molecular baseline).
        """
        bsz = g.shape[0]
        device = g.device

        gn = self.g_norm(g)
        if self.endpoint_emb is not None:
            u = torch.cat([gn, self.endpoint_emb(endpoint_id)], dim=-1)
        else:
            u = gn

        nm_eff = torch.zeros_like(nm, dtype=torch.bool) if mol_only else nm.bool()
        tm_eff = torch.zeros_like(tm, dtype=torch.bool) if mol_only else tm.bool()

        if self.training and token_dropout > 0.0 and not mol_only:
            if self.n_numeric > 0:
                keep_n = torch.rand(nm_eff.shape, device=device) >= token_dropout
                nm_eff = nm_eff & keep_n
            if self.n_text > 0:
                keep_t = torch.rand(tm_eff.shape, device=device) >= token_dropout
                tm_eff = tm_eff & keep_t

        tokens_list: list[torch.Tensor] = []
        masks_list: list[torch.Tensor] = []

        if self.n_numeric > 0:
            z_clean = torch.where(nm_eff, z, torch.zeros_like(z))
            h_num = z_clean.unsqueeze(-1) * self.num_a.unsqueeze(0) + self.num_b.unsqueeze(0)
            if self.num_out is not None:
                h_num = self.num_out(F.gelu(h_num))
            h_num = h_num + self.field_emb[: self.n_numeric].unsqueeze(0)
            tokens_list.append(h_num)
            masks_list.append(nm_eff)
        else:
            z_clean = torch.zeros((bsz, 0), device=device, dtype=g.dtype)

        if self.n_text > 0:
            t_in = text * math.sqrt(self.text_dim) if self.text_input == "scaled" else text
            t_in = torch.where(tm_eff.unsqueeze(-1), t_in, torch.zeros_like(t_in))
            h_txt = self.text_proj(t_in) + self.field_emb[self.n_numeric :].unsqueeze(0)
            tokens_list.append(h_txt)
            masks_list.append(tm_eff)

        if tokens_list:
            kv = self.key_norm(torch.cat(tokens_list, dim=1))
            kv_mask = torch.cat(masks_list, dim=1)
            kv = torch.where(kv_mask.unsqueeze(-1), kv, torch.zeros_like(kv))
        else:
            kv = torch.zeros((bsz, 0, self.width), device=device, dtype=g.dtype)
            kv_mask = torch.zeros((bsz, 0), device=device, dtype=torch.bool)

        if self.register_token is not None:
            reg = self.register_token.expand(bsz, -1, -1)
            reg_mask = torch.ones((bsz, 1), device=device, dtype=torch.bool)
            kv = torch.cat([reg, kv], dim=1)
            kv_mask = torch.cat([reg_mask, kv_mask], dim=1)

        q = self.query_proj(u).unsqueeze(1)
        key_padding_mask = ~kv_mask
        for blk in self.blocks:
            q = blk(q, kv, key_padding_mask=key_padding_mask)
        pooled = self.out_norm(q).squeeze(1)

        base = self.molecular_head(u).squeeze(-1)
        ctx_parts = [u, pooled]
        if self.bypass and self.n_numeric > 0:
            ctx_parts.extend([z_clean, nm_eff.to(g.dtype)])
        corr = self.context_head(torch.cat(ctx_parts, dim=-1)).squeeze(-1)
        return base + corr
