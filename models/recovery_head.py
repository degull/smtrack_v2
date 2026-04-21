from __future__ import annotations

import os
import sys
from typing import Tuple

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)


def _build_activation(name: str) -> nn.Module:
    name = str(name).lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name in ["silu", "swish"]:
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unsupported activation: {name}")


class RecoveryHead(nn.Module):
    """
    Lightweight recovery branch.

    Input:
        x_tokens: [B, N, C]

    Output:
        recovery_boxes : [B, 4]  (cx, cy, w, h) normalized to [0,1]
        recovery_scores: [B, 1]  (logit)
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        act_layer: str = "gelu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)

        layers = []
        in_dim = dim
        act = _build_activation(act_layer)
        for _ in range(max(1, num_layers)):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(act.__class__())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)

        self.box_proj = nn.Linear(hidden_dim, 4)
        self.score_proj = nn.Linear(hidden_dim, 1)

        self.norm = nn.LayerNorm(dim)

    def forward(self, x_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x_tokens.dim() != 3:
            raise ValueError(f"x_tokens must be [B,N,C], got {list(x_tokens.shape)}")

        x = self.norm(x_tokens)
        pooled = x.mean(dim=1)  # [B,C]
        feat = self.mlp(pooled)

        recovery_boxes = torch.sigmoid(self.box_proj(feat))
        recovery_scores = self.score_proj(feat)
        return recovery_boxes, recovery_scores


def build_recovery_head_from_config(cfg) -> RecoveryHead:
    dim = int(getattr(cfg.model, "embed_dim", 256))
    hidden_dim = int(getattr(cfg.model, "recovery_head_hidden_dim", dim))
    num_layers = int(getattr(cfg.model, "recovery_head_num_layers", 2))
    act_layer = str(getattr(cfg.model, "recovery_head_act", "gelu"))
    dropout = float(getattr(cfg.model, "recovery_head_dropout", 0.0))

    return RecoveryHead(
        dim=dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        act_layer=act_layer,
        dropout=dropout,
    )