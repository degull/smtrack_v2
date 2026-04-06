# models/air.py

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    elif name == "relu":
        return nn.ReLU(inplace=True)
    elif name == "silu" or name == "swish":
        return nn.SiLU(inplace=True)
    elif name == "identity" or name == "none":
        return nn.Identity()
    else:
        raise ValueError(f"Unsupported activation: {name}")


class AIR(nn.Module):
    """
    Adaptive Interaction Refinement

    Purpose:
        Perform lightweight adaptive interaction refinement on token features.

    Inputs:
        x: [B, N, C]

    Outputs:
        y: [B, N, C]

    Main idea:
        1) Normalize tokens
        2) Build lightweight query/key interaction
        3) Aggregate global token context
        4) Generate adaptive gate from local + contextual information
        5) Residual refinement with learnable scaling

    Notes:
        - Designed to be lighter than full attention.
        - Useful as a final token refinement stage before bbox head.
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: int = 128,
        act_layer: str = "gelu",
        drop: float = 0.0,
        qk_dim: int | None = None,
        use_gate: bool = True,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        self.dim = dim
        self.hidden_dim = hidden_dim
        self.qk_dim = qk_dim if qk_dim is not None else max(dim // 2, 32)
        self.use_gate = use_gate
        self.temperature = temperature

        self.norm = nn.LayerNorm(dim)

        # lightweight interaction branch
        self.q_proj = nn.Linear(dim, self.qk_dim, bias=True)
        self.k_proj = nn.Linear(dim, self.qk_dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)

        # local refinement branch
        self.local_mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim, bias=True),
        )

        # context fusion
        self.context_proj = nn.Linear(dim, dim, bias=True)

        if use_gate:
            self.gate_mlp = nn.Sequential(
                nn.Linear(dim * 2, hidden_dim, bias=True),
                build_activation(act_layer),
                nn.Dropout(drop),
                nn.Linear(hidden_dim, dim, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.gate_mlp = None

        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.drop = nn.Dropout(drop)

        # stable residual init
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ):
        """
        Args:
            x: [B, N, C]
            return_aux: whether to return debug aux dict

        Returns:
            y: [B, N, C]
            aux (optional): dict
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be torch.Tensor, got {type(x)}")
        if x.dim() != 3:
            raise ValueError(f"x must be [B, N, C], got shape {list(x.shape)}")

        B, N, C = x.shape
        if C != self.dim:
            raise ValueError(
                f"Input channel mismatch: expected dim={self.dim}, got {C}"
            )

        x_norm = self.norm(x)  # [B, N, C]

        q = self.q_proj(x_norm)  # [B, N, D]
        k = self.k_proj(x_norm)  # [B, N, D]
        v = self.v_proj(x_norm)  # [B, N, C]

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.temperature  # [B, N, N]
        attn = F.softmax(attn_scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)

        global_context = torch.matmul(attn, v)           # [B, N, C]
        global_context = self.context_proj(global_context)

        local_update = self.local_mlp(x_norm)            # [B, N, C]

        fused_context = local_update + global_context    # [B, N, C]

        if self.use_gate:
            gate_input = torch.cat([x, fused_context], dim=-1)  # [B, N, 2C]
            gate = self.gate_mlp(gate_input)                    # [B, N, C]
            refined = gate * fused_context
        else:
            gate = None
            refined = fused_context

        update = self.out_proj(refined)
        update = self.drop(update)

        y = x + self.gamma * update

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "attn_scores": attn_scores,        # [B, N, N]
                "attn": attn,                      # [B, N, N]
                "global_context": global_context,  # [B, N, C]
                "local_update": local_update,      # [B, N, C]
                "fused_context": fused_context,    # [B, N, C]
                "gamma": self.gamma.detach(),
            }
            if gate is not None:
                aux["gate"] = gate
            return y, aux

        return y

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, hidden_dim={self.hidden_dim}, "
            f"qk_dim={self.qk_dim}, use_gate={self.use_gate}, "
            f"temperature={self.temperature}"
        )


def build_air_from_config(cfg) -> AIR:
    return AIR(
        dim=cfg.model.embed_dim,
        hidden_dim=cfg.model.air_hidden_dim,
        act_layer=cfg.model.act_layer,
        drop=cfg.model.air_dropout,
        qk_dim=max(cfg.model.embed_dim // 2, 32),
        use_gate=True,
        temperature=1.0,
    )


if __name__ == "__main__":
    import os
    import sys

    ROOT = os.path.dirname(os.path.dirname(__file__))
    if ROOT not in sys.path:
        sys.path.append(ROOT)

    from configs.default import get_config

    cfg = get_config()
    model = build_air_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)

    y, aux = model(x, return_aux=True)

    print("=== AIR Test ===")
    print("input x         :", x.shape)
    print("output y        :", y.shape)
    print("attn_scores     :", aux["attn_scores"].shape)
    print("attn            :", aux["attn"].shape)
    print("global_context  :", aux["global_context"].shape)
    print("local_update    :", aux["local_update"].shape)
    print("fused_context   :", aux["fused_context"].shape)
    if "gate" in aux:
        print("gate            :", aux["gate"].shape)
    print("gamma           :", aux["gamma"].shape)