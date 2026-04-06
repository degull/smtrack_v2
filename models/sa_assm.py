# models/sa_assm.py

from __future__ import annotations

from typing import Dict, Optional, Tuple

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


def masked_softmax(scores: torch.Tensor, mask: Optional[torch.Tensor], dim: int = -1) -> torch.Tensor:
    if mask is None:
        attn = F.softmax(scores, dim=dim)
    else:
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = F.softmax(scores, dim=dim)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
    return attn


class SAAssm(nn.Module):
    """
    Search-Aware ASSM

    Purpose:
        Refine search tokens by selecting semantically important search tokens
        and redistributing that context to all tokens.

    Inputs:
        x: [B, N, C]

    Outputs:
        y: [B, N, C]

    Main idea:
        1) Compute token importance score from search tokens
        2) Select top-k important search tokens
        3) Build query-key-value interaction between all tokens and selected tokens
        4) Aggregate selected-token context
        5) Gate + residual fusion

    Notes:
        - Unlike TGSN, this module is self-aware and only uses search tokens.
        - Useful after backbone to highlight informative token groups.
    """

    def __init__(
        self,
        dim: int = 256,
        state_dim: int = 256,
        num_tokens: int = 16,
        expand_ratio: float = 2.0,
        act_layer: str = "gelu",
        drop: float = 0.0,
        qkv_bias: bool = True,
        use_gate: bool = True,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if state_dim <= 0:
            raise ValueError(f"state_dim must be > 0, got {state_dim}")
        if num_tokens <= 0:
            raise ValueError(f"num_tokens must be > 0, got {num_tokens}")
        if expand_ratio <= 0:
            raise ValueError(f"expand_ratio must be > 0, got {expand_ratio}")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        self.dim = dim
        self.state_dim = state_dim
        self.num_tokens = num_tokens
        self.expand_ratio = expand_ratio
        self.use_gate = use_gate
        self.temperature = temperature

        self.norm = nn.LayerNorm(dim)

        # token importance scoring
        hidden_score_dim = int(dim * expand_ratio)
        self.score_mlp = nn.Sequential(
            nn.Linear(dim, hidden_score_dim, bias=True),
            build_activation(act_layer),
            nn.Linear(hidden_score_dim, 1, bias=True),
        )

        # selected token attention
        self.q_proj = nn.Linear(dim, state_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, state_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, state_dim, bias=qkv_bias)

        self.context_proj = nn.Linear(state_dim, dim, bias=True)

        if use_gate:
            self.gate_mlp = nn.Sequential(
                nn.Linear(dim * 2, dim, bias=True),
                build_activation(act_layer),
                nn.Linear(dim, dim, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.gate_mlp = None

        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.drop = nn.Dropout(drop)

        # stable residual init
        self.gamma = nn.Parameter(torch.zeros(1))

    def _select_top_tokens(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, N, C]

        Returns:
            selected_tokens: [B, K, C]
            scores: [B, N]
            topk_indices: [B, K]
        """
        B, N, C = x.shape
        K = min(self.num_tokens, N)

        scores = self.score_mlp(x).squeeze(-1)  # [B, N]
        topk_scores, topk_indices = torch.topk(scores, k=K, dim=-1)  # [B, K]

        gather_index = topk_indices.unsqueeze(-1).expand(-1, -1, C)  # [B, K, C]
        selected_tokens = torch.gather(x, dim=1, index=gather_index)  # [B, K, C]

        return selected_tokens, scores, topk_indices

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

        x_norm = self.norm(x)

        selected_tokens, token_scores, topk_indices = self._select_top_tokens(x_norm)  # [B, K, C]

        q = self.q_proj(x_norm)           # [B, N, S]
        k = self.k_proj(selected_tokens)  # [B, K, S]
        v = self.v_proj(selected_tokens)  # [B, K, S]

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.temperature  # [B, N, K]
        attn = F.softmax(attn_scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)

        context = torch.matmul(attn, v)           # [B, N, S]
        context = self.context_proj(context)      # [B, N, C]

        if self.use_gate:
            gate_input = torch.cat([x, context], dim=-1)  # [B, N, 2C]
            gate = self.gate_mlp(gate_input)              # [B, N, C]
            fused = gate * context
        else:
            gate = None
            fused = context

        update = self.out_proj(fused)
        update = self.drop(update)

        y = x + self.gamma * update

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "token_scores": token_scores,        # [B, N]
                "topk_indices": topk_indices,        # [B, K]
                "selected_tokens": selected_tokens,  # [B, K, C]
                "attn_scores": attn_scores,          # [B, N, K]
                "attn": attn,                        # [B, N, K]
                "context": context,                  # [B, N, C]
                "gamma": self.gamma.detach(),
            }
            if gate is not None:
                aux["gate"] = gate
            return y, aux

        return y

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, state_dim={self.state_dim}, "
            f"num_tokens={self.num_tokens}, expand_ratio={self.expand_ratio}, "
            f"use_gate={self.use_gate}, temperature={self.temperature}"
        )


def build_sa_assm_from_config(cfg) -> SAAssm:
    return SAAssm(
        dim=cfg.model.embed_dim,
        state_dim=cfg.model.sa_assm_state_dim,
        num_tokens=cfg.model.sa_assm_num_tokens,
        expand_ratio=cfg.model.sa_assm_expand_ratio,
        act_layer=cfg.model.act_layer,
        drop=cfg.model.drop_rate,
        qkv_bias=True,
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
    model = build_sa_assm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)

    y, aux = model(x, return_aux=True)

    print("=== SA-ASSM Test ===")
    print("input x         :", x.shape)
    print("output y        :", y.shape)
    print("token_scores    :", aux["token_scores"].shape)
    print("topk_indices    :", aux["topk_indices"].shape)
    print("selected_tokens :", aux["selected_tokens"].shape)
    print("attn_scores     :", aux["attn_scores"].shape)
    print("attn            :", aux["attn"].shape)
    print("context         :", aux["context"].shape)
    if "gate" in aux:
        print("gate            :", aux["gate"].shape)
    print("gamma           :", aux["gamma"].shape)