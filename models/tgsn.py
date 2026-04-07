# models/tgsn.py

from __future__ import annotations
import os
import sys
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)


def _build_activation(name: str) -> nn.Module:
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


class TGSN(nn.Module):
    """
    Template-Guided Semantic Neighboring
    ------------------------------------------------------------
    User-described target behavior:
        1) Build template prototype p_t from template tokens
        2) Measure semantic consistency between each search token and p_t
        3) Generate semantic gate g_j
        4) Refine search token by:
               z_hat_j = z_j + gamma * g_j * phi(z_j)

    Inputs:
        template_tokens: [B, Nt, C]
        search_tokens  : [B, Ns, C]

    Outputs:
        refined_search : [B, Ns, C]
        aux (optional)
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: int | None = None,
        act_layer: str = "gelu",
        qkv_bias: bool = True,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")

        self.dim = dim
        self.hidden_dim = hidden_dim if hidden_dim is not None else dim

        self.template_norm = nn.LayerNorm(dim)
        self.search_norm = nn.LayerNorm(dim)

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.phi = nn.Sequential(
            nn.Linear(dim, self.hidden_dim, bias=True),
            _build_activation(act_layer),
            nn.Dropout(proj_drop),
            nn.Linear(self.hidden_dim, dim, bias=True),
        )

        # scalar semantic gate per token
        self.gate_bias = nn.Parameter(torch.zeros(1))
        self.gamma = nn.Parameter(torch.ones(1) * 0.1)

        self.out_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        template_tokens: torch.Tensor,
        search_tokens: torch.Tensor,
        return_aux: bool = False,
    ):
        if template_tokens.dim() != 3:
            raise ValueError(
                f"template_tokens must be [B, Nt, C], got {list(template_tokens.shape)}"
            )
        if search_tokens.dim() != 3:
            raise ValueError(
                f"search_tokens must be [B, Ns, C], got {list(search_tokens.shape)}"
            )

        Bt, Nt, Ct = template_tokens.shape
        Bs, Ns, Cs = search_tokens.shape

        if Bt != Bs:
            raise ValueError(f"Batch mismatch: template={Bt}, search={Bs}")
        if Ct != self.dim or Cs != self.dim:
            raise ValueError(
                f"Channel mismatch: expected dim={self.dim}, got template={Ct}, search={Cs}"
            )

        # --------------------------------------------------
        # (1) Template prototype
        # p_t = 1/N_t sum_i Z_t^(i)
        # --------------------------------------------------
        z_t = self.template_norm(template_tokens)          # [B, Nt, C]
        z_s = self.search_norm(search_tokens)             # [B, Ns, C]

        p_t = z_t.mean(dim=1)                             # [B, C]

        # --------------------------------------------------
        # (2) Similarity-based scalar gate
        # g_j = sigmoid( (W_q z_s^j)^T (W_k p_t) / sqrt(d) )
        # --------------------------------------------------
        q = self.q_proj(z_s)                              # [B, Ns, C]
        k = self.k_proj(p_t).unsqueeze(1)                 # [B, 1, C]

        scale = self.dim ** 0.5
        sim = (q * k).sum(dim=-1, keepdim=True) / scale   # [B, Ns, 1]
        gate = torch.sigmoid(sim + self.gate_bias)        # [B, Ns, 1]

        # --------------------------------------------------
        # (3) Semantic refinement
        # z_hat_j = z_j + gamma * g_j * phi(z_j)
        # --------------------------------------------------
        phi_out = self.phi(z_s)                           # [B, Ns, C]
        phi_out = self.out_drop(phi_out)

        refined_search = search_tokens + self.gamma * gate * phi_out

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "template_prototype": p_t,   # [B, C]
                "similarity": sim,           # [B, Ns, 1]
                "gate": gate,                # [B, Ns, 1]
                "phi_out": phi_out,          # [B, Ns, C]
                "gamma": self.gamma.detach(),
            }
            return refined_search, aux

        return refined_search

    def extra_repr(self) -> str:
        return f"dim={self.dim}, hidden_dim={self.hidden_dim}"


def build_tgsn_from_config(cfg) -> TGSN:
    hidden_dim = getattr(cfg.model, "tgsn_hidden_dim", cfg.model.embed_dim)
    return TGSN(
        dim=cfg.model.embed_dim,
        hidden_dim=hidden_dim,
        act_layer=getattr(cfg.model, "act_layer", "gelu"),
        qkv_bias=True,
        proj_drop=getattr(cfg.model, "drop_rate", 0.0),
    )


if __name__ == "__main__":
    from configs.default import get_config

    cfg = get_config()
    model = build_tgsn_from_config(cfg)

    template_tokens = torch.randn(2, 64, cfg.model.embed_dim)
    search_tokens = torch.randn(2, 256, cfg.model.embed_dim)

    refined, aux = model(template_tokens, search_tokens, return_aux=True)

    print("=== TGSN Test ===")
    print("template_tokens      :", template_tokens.shape)
    print("search_tokens        :", search_tokens.shape)
    print("refined_search       :", refined.shape)
    print("template_prototype   :", aux["template_prototype"].shape)
    print("similarity           :", aux["similarity"].shape)
    print("gate                 :", aux["gate"].shape)
    print("phi_out              :", aux["phi_out"].shape)
    print("gamma                :", aux["gamma"].shape)