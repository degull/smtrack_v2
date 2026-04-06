# models/tgsn.py

from __future__ import annotations
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "silu" or name == "swish":
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unsupported activation: {name}")


def _masked_softmax(scores: torch.Tensor, mask: Optional[torch.Tensor], dim: int = -1) -> torch.Tensor:
    """
    Args:
        scores: [B, Ns, Nt]
        mask:   [B, Ns, Nt] with True for valid entries, False for masked
    """
    if mask is None:
        return F.softmax(scores, dim=dim)

    scores = scores.masked_fill(~mask, float("-inf"))
    attn = F.softmax(scores, dim=dim)

    # if an entire row becomes masked, softmax can produce NaN
    attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
    return attn


class TGSN(nn.Module):
    """
    Template Guided Semantic Neighboring

    Purpose:
        Refine search tokens using semantically similar template tokens.

    Inputs:
        template_tokens: [B, Nt, C]
        search_tokens:   [B, Ns, C]

    Outputs:
        refined_search: [B, Ns, C]
        aux: dict containing attention / indices / gate if requested

    Core idea:
        1) Project search as query, template as key/value
        2) Compute semantic similarity between each search token and all template tokens
        3) Keep only top-k template neighbors per search token
        4) Aggregate template context
        5) Fuse aggregated template context into search tokens with gated residual update
    """

    def __init__(
        self,
        dim: int = 256,
        topk: int = 8,
        temperature: float = 1.0,
        qkv_bias: bool = True,
        proj_drop: float = 0.0,
        act_layer: str = "gelu",
        use_gate: bool = True,
        return_attention: bool = False,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if topk <= 0:
            raise ValueError(f"topk must be > 0, got {topk}")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        self.dim = dim
        self.topk = topk
        self.temperature = temperature
        self.use_gate = use_gate
        self.return_attention = return_attention

        self.template_norm = nn.LayerNorm(dim)
        self.search_norm = nn.LayerNorm(dim)

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.context_proj = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.out_drop = nn.Dropout(proj_drop)

        if use_gate:
            self.gate_mlp = nn.Sequential(
                nn.Linear(dim * 2, dim, bias=True),
                _build_activation(act_layer),
                nn.Linear(dim, dim, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.gate_mlp = None

        # learnable residual scaling for stable start
        self.gamma = nn.Parameter(torch.zeros(1))

    def _compute_similarity(
        self,
        template_tokens: torch.Tensor,
        search_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            q: [B, Ns, C]
            k: [B, Nt, C]
            scores: [B, Ns, Nt]
        """
        z = self.template_norm(template_tokens)
        x = self.search_norm(search_tokens)

        q = self.q_proj(x)  # [B, Ns, C]
        k = self.k_proj(z)  # [B, Nt, C]

        # cosine-like stabilized similarity
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.temperature  # [B, Ns, Nt]
        return q, k, scores

    def _build_topk_mask(self, scores: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            scores: [B, Ns, Nt]

        Returns:
            mask:        [B, Ns, Nt] bool
            topk_indices:[B, Ns, k]
        """
        B, Ns, Nt = scores.shape
        k = min(k, Nt)

        topk_scores, topk_indices = torch.topk(scores, k=k, dim=-1)  # [B, Ns, k]

        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(-1, topk_indices, True)

        return mask, topk_indices

    def forward(
        self,
        template_tokens: torch.Tensor,
        search_tokens: torch.Tensor,
        return_aux: bool = False,
    ):
        """
        Args:
            template_tokens: [B, Nt, C]
            search_tokens:   [B, Ns, C]
            return_aux: whether to return debug aux dict

        Returns:
            refined_search: [B, Ns, C]
            aux (optional): dict
        """
        if template_tokens.dim() != 3:
            raise ValueError(
                f"template_tokens must be [B, Nt, C], got {list(template_tokens.shape)}"
            )
        if search_tokens.dim() != 3:
            raise ValueError(
                f"search_tokens must be [B, Ns, C], got {list(search_tokens.shape)}"
            )

        Bz, Nt, Cz = template_tokens.shape
        Bx, Ns, Cx = search_tokens.shape

        if Bz != Bx:
            raise ValueError(f"Batch mismatch: template {Bz}, search {Bx}")
        if Cz != self.dim or Cx != self.dim:
            raise ValueError(
                f"Channel mismatch: expected dim={self.dim}, got template={Cz}, search={Cx}"
            )

        _, _, scores = self._compute_similarity(template_tokens, search_tokens)
        mask, topk_indices = self._build_topk_mask(scores, self.topk)

        attn = _masked_softmax(scores, mask, dim=-1)  # [B, Ns, Nt]

        z = self.template_norm(template_tokens)
        v = self.v_proj(z)  # [B, Nt, C]

        context = torch.matmul(attn, v)               # [B, Ns, C]
        context = self.context_proj(context)          # [B, Ns, C]

        if self.use_gate:
            gate_input = torch.cat([search_tokens, context], dim=-1)  # [B, Ns, 2C]
            gate = self.gate_mlp(gate_input)                          # [B, Ns, C]
            fused = gate * context
        else:
            gate = None
            fused = context

        update = self.out_proj(fused)
        update = self.out_drop(update)

        refined_search = search_tokens + self.gamma * update

        if return_aux or self.return_attention:
            aux: Dict[str, torch.Tensor] = {
                "scores": scores,
                "attn": attn,
                "topk_indices": topk_indices,
                "context": context,
                "gamma": self.gamma.detach(),
            }
            if gate is not None:
                aux["gate"] = gate
            return refined_search, aux

        return refined_search

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, topk={self.topk}, temperature={self.temperature}, "
            f"use_gate={self.use_gate}, return_attention={self.return_attention}"
        )


def build_tgsn_from_config(cfg) -> TGSN:
    return TGSN(
        dim=cfg.model.embed_dim,
        topk=cfg.model.tgsn_topk,
        temperature=cfg.model.tgsn_temp,
        qkv_bias=True,
        proj_drop=cfg.model.drop_rate,
        act_layer=cfg.model.act_layer,
        use_gate=True,
        return_attention=False,
    )


if __name__ == "__main__":
    import os
    import sys

    ROOT = os.path.dirname(os.path.dirname(__file__))
    if ROOT not in sys.path:
        sys.path.append(ROOT)

    from configs.default import get_config

    cfg = get_config()
    model = build_tgsn_from_config(cfg)

    template_tokens = torch.randn(2, 64, cfg.model.embed_dim)
    search_tokens = torch.randn(2, 256, cfg.model.embed_dim)

    refined_search, aux = model(template_tokens, search_tokens, return_aux=True)

    print("=== TGSN Test ===")
    print("template_tokens :", template_tokens.shape)
    print("search_tokens   :", search_tokens.shape)
    print("refined_search  :", refined_search.shape)
    print("scores          :", aux["scores"].shape)
    print("attn            :", aux["attn"].shape)
    print("topk_indices    :", aux["topk_indices"].shape)
    if "gate" in aux:
        print("gate            :", aux["gate"].shape)
    print("gamma           :", aux["gamma"].shape)