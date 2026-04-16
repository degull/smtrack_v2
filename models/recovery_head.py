from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class MLPHead(nn.Module):
    """
    Simple MLP head:
        in_dim -> hidden_dim -> ... -> out_dim
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        assert num_layers >= 1, "num_layers must be >= 1"

        layers = []
        if num_layers == 1:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                if i < len(dims) - 2:
                    layers.append(nn.GELU())
                    if dropout > 0:
                        layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RecoveryHead(nn.Module):
    """
    Recovery Head

    Input:
        x: [B, N, C]   (AIR output tokens)

    Output:
        recovery_boxes:  [B, 4]   in normalized cx, cy, w, h
        recovery_scores: [B, 1]   raw logits (NOT sigmoid)

    Design:
        1) token-wise logits
        2) softmax token weighting
        3) weighted token pooling
        4) pooled feature -> bbox head / score head
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # token importance for recovery
        self.token_score = nn.Linear(embed_dim, 1)

        # optional recovery feature refinement after weighted pooling
        self.recovery_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, embed_dim),
            nn.GELU(),
        )

        # bbox regression head: normalized cx, cy, w, h
        self.bbox_head = MLPHead(
            in_dim=embed_dim,
            hidden_dim=hidden_dim,
            out_dim=4,
            num_layers=num_layers,
            dropout=dropout,
        )

        # recovery confidence head (logit)
        self.score_head = MLPHead(
            in_dim=embed_dim,
            hidden_dim=hidden_dim,
            out_dim=1,
            num_layers=max(2, num_layers - 1),
            dropout=dropout,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def _weighted_pool(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, N, C]

        Returns:
            pooled: [B, C]
            token_logits: [B, N, 1]
            token_weights: [B, N, 1]
        """
        token_logits = self.token_score(x)                    # [B, N, 1]
        token_weights = torch.softmax(token_logits, dim=1)    # [B, N, 1]
        pooled = (x * token_weights).sum(dim=1)               # [B, C]
        return pooled, token_logits, token_weights

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ):
        """
        Args:
            x: [B, N, C]

        Returns:
            recovery_boxes: [B, 4]  normalized (cx, cy, w, h) in [0,1]
            recovery_scores: [B, 1] raw logit
            aux (optional)
        """
        if x.ndim != 3:
            raise ValueError(f"RecoveryHead expects [B, N, C], got shape={list(x.shape)}")

        pooled, token_logits, token_weights = self._weighted_pool(x)   # [B, C]
        recovery_feat = self.recovery_proj(pooled)                     # [B, C]

        recovery_boxes = self.bbox_head(recovery_feat).sigmoid()       # [B, 4]
        recovery_scores = self.score_head(recovery_feat)               # [B, 1]

        if not return_aux:
            return recovery_boxes, recovery_scores

        aux: Dict[str, torch.Tensor] = {
            "token_logits": token_logits,      # [B, N, 1]
            "token_weights": token_weights,    # [B, N, 1]
            "pooled": pooled,                  # [B, C]
            "recovery_feat": recovery_feat,    # [B, C]
        }
        return recovery_boxes, recovery_scores, aux


def build_recovery_head_from_config(cfg) -> RecoveryHead:
    """
    Config-driven builder.

    Required/optional config fields:
        cfg.model.embed_dim
        cfg.model.recovery_head_dim         (optional, fallback=bbox_head_dim or embed_dim)
        cfg.model.recovery_head_layers      (optional, fallback=bbox_head_layers or 3)
        cfg.model.recovery_head_dropout     (optional, fallback=0.0)
    """
    embed_dim = int(cfg.model.embed_dim)

    hidden_dim = int(
        getattr(
            cfg.model,
            "recovery_head_dim",
            getattr(cfg.model, "bbox_head_dim", embed_dim),
        )
    )
    num_layers = int(
        getattr(
            cfg.model,
            "recovery_head_layers",
            getattr(cfg.model, "bbox_head_layers", 3),
        )
    )
    dropout = float(
        getattr(
            cfg.model,
            "recovery_head_dropout",
            0.0,
        )
    )

    return RecoveryHead(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    )