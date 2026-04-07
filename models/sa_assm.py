# models/sa_assm.py

from __future__ import annotations
import math
import os
import sys
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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


def build_token_coords(
    batch_size: int,
    num_tokens: int,
    grid_size: Optional[Tuple[int, int]],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Return normalized token coordinates in [0,1].
    coords: [B, N, 2]
    """
    if grid_size is None:
        side = int(math.sqrt(num_tokens))
        if side * side != num_tokens:
            xs = torch.linspace(0.0, 1.0, steps=num_tokens, device=device, dtype=dtype)
            ys = torch.zeros_like(xs)
            coords = torch.stack([xs, ys], dim=-1)  # [N,2]
            coords = coords.unsqueeze(0).repeat(batch_size, 1, 1)
            return coords
        H, W = side, side
    else:
        H, W = grid_size

    if H * W != num_tokens:
        xs = torch.linspace(0.0, 1.0, steps=num_tokens, device=device, dtype=dtype)
        ys = torch.zeros_like(xs)
        coords = torch.stack([xs, ys], dim=-1)
        coords = coords.unsqueeze(0).repeat(batch_size, 1, 1)
        return coords

    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, steps=H, device=device, dtype=dtype),
        torch.linspace(0.0, 1.0, steps=W, device=device, dtype=dtype),
        indexing="ij",
    )
    coords = torch.stack([xx, yy], dim=-1).view(1, H * W, 2).repeat(batch_size, 1, 1)
    return coords


class SAAssm(nn.Module):
    """
    Spatial-Aware ASSM
    ------------------------------------------------------------
    User-described target behavior:
        1) Search token relation modeling
        2) Inject spatial prior
        3) Inject temporal prior
        4) Refine token by context-aware weighted relation

    Mathematical intent:
        R_ij = softmax_j( (W_q Z_i)^T (W_k Z_j) / sqrt(d) )
        R_tilde_ij = R_ij * psi(temporal, spatial)
        Z'_i = Z_i + sum_j R_tilde_ij W_v Z_j

    Inputs:
        x: [B, N, C]
        search_grid: optional (H, W)
        temporal_ref: optional [B, N, C] for previous/temporal reference
    """

    def __init__(
        self,
        dim: int = 256,
        relation_dim: int = 256,
        hidden_dim: int | None = None,
        act_layer: str = "gelu",
        drop: float = 0.0,
        qkv_bias: bool = True,
        spatial_sigma: float = 0.25,
        temporal_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if relation_dim <= 0:
            raise ValueError(f"relation_dim must be > 0, got {relation_dim}")
        if spatial_sigma <= 0:
            raise ValueError(f"spatial_sigma must be > 0, got {spatial_sigma}")

        self.dim = dim
        self.relation_dim = relation_dim
        self.hidden_dim = hidden_dim if hidden_dim is not None else dim
        self.temporal_hidden_dim = (
            temporal_hidden_dim if temporal_hidden_dim is not None else dim
        )
        self.spatial_sigma = spatial_sigma

        self.norm = nn.LayerNorm(dim)

        self.q_proj = nn.Linear(dim, relation_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, relation_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)

        # token-wise temporal consistency estimator
        self.temporal_mlp = nn.Sequential(
            nn.Linear(dim * 2, self.temporal_hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Linear(self.temporal_hidden_dim, 1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Linear(dim, self.hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(self.hidden_dim, dim, bias=True),
        )

        self.drop = nn.Dropout(drop)
        self.gamma = nn.Parameter(torch.ones(1) * 0.1)

    def _build_spatial_prior(
        self,
        batch_size: int,
        num_tokens: int,
        grid_size: Optional[Tuple[int, int]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        spatial_prior: [B, N, N]
        Higher for spatially close tokens.
        """
        coords = build_token_coords(
            batch_size=batch_size,
            num_tokens=num_tokens,
            grid_size=grid_size,
            device=device,
            dtype=dtype,
        )  # [B,N,2]

        diff = coords.unsqueeze(2) - coords.unsqueeze(1)   # [B,N,N,2]
        dist2 = (diff ** 2).sum(dim=-1)                    # [B,N,N]

        spatial_prior = torch.exp(-dist2 / (2.0 * (self.spatial_sigma ** 2)))
        return spatial_prior.clamp(min=1e-6)

    def _build_temporal_prior(
        self,
        x_norm: torch.Tensor,
        temporal_ref: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build pairwise temporal prior from token-wise temporal consistency.

        temporal_ref:
            - None -> use x itself as fallback
            - [B, N, C]
        """
        if temporal_ref is None:
            temporal_ref = x_norm
        else:
            if temporal_ref.shape != x_norm.shape:
                raise ValueError(
                    f"temporal_ref shape mismatch: expected {list(x_norm.shape)}, got {list(temporal_ref.shape)}"
                )

        temporal_ref = F.layer_norm(temporal_ref, normalized_shape=(temporal_ref.shape[-1],))

        temporal_input = torch.cat([x_norm, temporal_ref], dim=-1)   # [B,N,2C]
        token_temporal = self.temporal_mlp(temporal_input)           # [B,N,1]

        # pairwise temporal prior
        temporal_prior = token_temporal @ token_temporal.transpose(-2, -1)  # [B,N,N]
        temporal_prior = temporal_prior.clamp(min=1e-6)

        return temporal_prior, token_temporal

    def forward(
        self,
        x: torch.Tensor,
        search_grid: Optional[Tuple[int, int]] = None,
        temporal_ref: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be torch.Tensor, got {type(x)}")
        if x.dim() != 3:
            raise ValueError(f"x must be [B, N, C], got shape {list(x.shape)}")

        B, N, C = x.shape
        if C != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {C}")

        x_norm = self.norm(x)

        q = self.q_proj(x_norm)  # [B,N,D]
        k = self.k_proj(x_norm)  # [B,N,D]
        v = self.v_proj(x_norm)  # [B,N,C]

        scale = self.relation_dim ** 0.5
        relation_logits = torch.matmul(q, k.transpose(-2, -1)) / scale  # [B,N,N]
        relation = F.softmax(relation_logits, dim=-1)                    # [B,N,N]

        spatial_prior = self._build_spatial_prior(
            batch_size=B,
            num_tokens=N,
            grid_size=search_grid,
            device=x.device,
            dtype=x.dtype,
        )  # [B,N,N]

        temporal_prior, token_temporal = self._build_temporal_prior(
            x_norm=x_norm,
            temporal_ref=temporal_ref,
        )  # [B,N,N], [B,N,1]

        psi = spatial_prior * temporal_prior                             # [B,N,N]
        relation_tilde = relation * psi
        relation_tilde = relation_tilde / (relation_tilde.sum(dim=-1, keepdim=True) + 1e-6)

        context = torch.matmul(relation_tilde, v)                       # [B,N,C]
        update = self.out_proj(context)
        update = self.drop(update)

        y = x + self.gamma * update

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "relation_logits": relation_logits,   # [B,N,N]
                "relation": relation,                 # [B,N,N]
                "spatial_prior": spatial_prior,       # [B,N,N]
                "temporal_prior": temporal_prior,     # [B,N,N]
                "psi": psi,                           # [B,N,N]
                "relation_tilde": relation_tilde,     # [B,N,N]
                "token_temporal": token_temporal,     # [B,N,1]
                "context": context,                   # [B,N,C]
                "gamma": self.gamma.detach(),
            }
            return y, aux

        return y

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, relation_dim={self.relation_dim}, "
            f"hidden_dim={self.hidden_dim}, spatial_sigma={self.spatial_sigma}"
        )


def build_sa_assm_from_config(cfg) -> SAAssm:
    return SAAssm(
        dim=cfg.model.embed_dim,
        relation_dim=getattr(cfg.model, "sa_assm_state_dim", cfg.model.embed_dim),
        hidden_dim=getattr(cfg.model, "sa_assm_hidden_dim", cfg.model.embed_dim),
        act_layer=getattr(cfg.model, "act_layer", "gelu"),
        drop=getattr(cfg.model, "drop_rate", 0.0),
        qkv_bias=True,
        spatial_sigma=getattr(cfg.model, "sa_assm_spatial_sigma", 0.25),
        temporal_hidden_dim=getattr(cfg.model, "sa_assm_temporal_hidden_dim", cfg.model.embed_dim),
    )


if __name__ == "__main__":
    from configs.default import get_config

    cfg = get_config()
    model = build_sa_assm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    temporal_ref = torch.randn(2, 256, cfg.model.embed_dim)

    y, aux = model(x, search_grid=(16, 16), temporal_ref=temporal_ref, return_aux=True)

    print("=== SA-ASSM Test ===")
    print("input x            :", x.shape)
    print("output y           :", y.shape)
    print("relation_logits    :", aux["relation_logits"].shape)
    print("relation           :", aux["relation"].shape)
    print("spatial_prior      :", aux["spatial_prior"].shape)
    print("temporal_prior     :", aux["temporal_prior"].shape)
    print("psi                :", aux["psi"].shape)
    print("relation_tilde     :", aux["relation_tilde"].shape)
    print("token_temporal     :", aux["token_temporal"].shape)
    print("context            :", aux["context"].shape)
    print("gamma              :", aux["gamma"].shape)