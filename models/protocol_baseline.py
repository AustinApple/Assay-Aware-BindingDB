"""Protocol-only baseline MLP (`Prot.`, Section 4.1 & Table S8).

Predicts binding affinity solely from the unit-normalized whole-protocol Qwen3
embedding (4096-d), concatenated with a learned 8-d endpoint embedding on multi-endpoint
assays (RBA and FPA), without any molecular structure or Boltz-2 input.

Architecture (Table S8):
  Linear(D, D) -> ReLU -> Linear(D, 384) -> ReLU
  -> Linear(384, 384) -> ReLU -> Linear(384, 384) -> ReLU -> Linear(384, 1)
where D = 4096 on single-endpoint assays (ITC, SPR) and D = 4104 on RBA and FPA.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class ProtocolBaseline(nn.Module):
    """Protocol-only MLP baseline (`Prot.`)."""

    def __init__(
        self,
        text_dim: int = 4096,
        multi_endpoint: bool = False,
        n_endpoints: int = 3,
        endpoint_dim: int = 8,
        hidden_dim: int = 384,
    ) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.multi_endpoint = multi_endpoint
        if multi_endpoint:
            self.endpoint_emb = nn.Embedding(n_endpoints, endpoint_dim)
            in_dim = text_dim + endpoint_dim
        else:
            self.endpoint_emb = None
            in_dim = text_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    @classmethod
    def from_config(cls, cfg: dict[str, Any], text_dim: int = 4096) -> "ProtocolBaseline":
        return cls(
            text_dim=text_dim,
            multi_endpoint=bool(cfg.get("multi_endpoint", False)),
        )

    def forward(self, whole_text: torch.Tensor, endpoint_id: torch.Tensor | None = None) -> torch.Tensor:
        if self.endpoint_emb is not None:
            if endpoint_id is None:
                raise ValueError("endpoint_id is required for multi-endpoint ProtocolBaseline")
            x = torch.cat([whole_text, self.endpoint_emb(endpoint_id)], dim=-1)
        else:
            x = whole_text
        return self.net(x).squeeze(-1)
