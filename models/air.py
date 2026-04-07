# models/air.py

from __future__ import annotations
import os
import sys
from typing import Dict

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)


def build_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name in ["silu", "swish"]:
        return nn.SiLU(inplace=True)
    if name in ["identity", "none"]:
        return nn.Identity()
    raise ValueError(f"Unsupported activation: {name}")


class AIR(nn.Module):
    """
    Adaptive Interaction Refinement
    ------------------------------------------------------------
    User-described target behavior:
        F_base   = SASM(Z)
        F_refine = SA-ASSM(Z)

        r = sigmoid(W_r * Pool(Z))
        F = (1-r) * F_base + r * F_refine

    Here r is implemented as channel-wise gate [B,1,C].
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: int = 128,
        act_layer: str = "gelu",
        drop: float = 0.0,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")

        self.dim = dim
        self.hidden_dim = hidden_dim

        # pool statistics from both branches
        self.gate_mlp = nn.Sequential(
            nn.Linear(dim * 3, hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim, bias=True),
            nn.Sigmoid(),
        )

    def forward(
        self,
        base_feat: torch.Tensor,
        refine_feat: torch.Tensor,
        return_aux: bool = False,
    ):
        """
        Args:
            base_feat  : [B, N, C] from SASM backbone
            refine_feat: [B, N, C] from SA-ASSM

        Returns:
            fused_feat : [B, N, C]
        """
        if not isinstance(base_feat, torch.Tensor):
            raise TypeError(f"base_feat must be torch.Tensor, got {type(base_feat)}")
        if not isinstance(refine_feat, torch.Tensor):
            raise TypeError(f"refine_feat must be torch.Tensor, got {type(refine_feat)}")

        if base_feat.dim() != 3 or refine_feat.dim() != 3:
            raise ValueError(
                f"base_feat/refine_feat must be [B,N,C], got {list(base_feat.shape)}, {list(refine_feat.shape)}"
            )
        if base_feat.shape != refine_feat.shape:
            raise ValueError(
                f"Shape mismatch: base_feat={list(base_feat.shape)}, refine_feat={list(refine_feat.shape)}"
            )

        B, N, C = base_feat.shape
        if C != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {C}")

        pooled_base = base_feat.mean(dim=1)                        # [B,C]
        pooled_refine = refine_feat.mean(dim=1)                    # [B,C]
        pooled_diff = (refine_feat - base_feat).abs().mean(dim=1)  # [B,C]

        gate_input = torch.cat([pooled_base, pooled_refine, pooled_diff], dim=-1)  # [B,3C]
        r = self.gate_mlp(gate_input).unsqueeze(1)                                     # [B,1,C]

        fused = (1.0 - r) * base_feat + r * refine_feat                                # [B,N,C]

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "pooled_base": pooled_base,      # [B,C]
                "pooled_refine": pooled_refine,  # [B,C]
                "pooled_diff": pooled_diff,      # [B,C]
                "gate": r,                       # [B,1,C]
            }
            return fused, aux

        return fused

    def extra_repr(self) -> str:
        return f"dim={self.dim}, hidden_dim={self.hidden_dim}"


def build_air_from_config(cfg) -> AIR:
    return AIR(
        dim=cfg.model.embed_dim,
        hidden_dim=getattr(cfg.model, "air_hidden_dim", max(cfg.model.embed_dim // 2, 64)),
        act_layer=getattr(cfg.model, "act_layer", "gelu"),
        drop=getattr(cfg.model, "air_dropout", 0.0),
    )


if __name__ == "__main__":
    from configs.default import get_config

    cfg = get_config()
    model = build_air_from_config(cfg)

    base_feat = torch.randn(2, 256, cfg.model.embed_dim)
    refine_feat = torch.randn(2, 256, cfg.model.embed_dim)

    fused, aux = model(base_feat, refine_feat, return_aux=True)

    print("=== AIR Test ===")
    print("base_feat        :", base_feat.shape)
    print("refine_feat      :", refine_feat.shape)
    print("fused            :", fused.shape)
    print("pooled_base      :", aux["pooled_base"].shape)
    print("pooled_refine    :", aux["pooled_refine"].shape)
    print("pooled_diff      :", aux["pooled_diff"].shape)
    print("gate             :", aux["gate"].shape)