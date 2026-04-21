from __future__ import annotations
import os
import sys
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    if name in ["identity", "none"]:
        return nn.Identity()
    raise ValueError(f"Unsupported activation: {name}")


class AIR(nn.Module):
    """
    AIR = Adaptive Instance Recovery

    Final simplified version:
      - build stable target prior
      - compute prototype direction from backbone feature x
      - recover feature mainly along prototype direction
      - remove weak/unused enhance/suppress side paths from actual output path
      - keep outputs/aux keys useful for probe

    Inputs
    ------
    x           : [B, N, C]   backbone output
    refine_feat : [B, N, C]   kept for interface compatibility
    target_prior: [B, N, 1] or None
    return_aux  : bool

    Outputs
    -------
    y           : [B, N, C]
    aux         : dict (optional)
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: Optional[int] = None,
        act_layer: str = "gelu",
        drop: float = 0.0,
        prior_floor: float = 0.10,
        prior_ceiling: float = 0.90,
        prior_smoothing: float = 0.85,
        recovery_gain: float = 1.00,
        keep_x_ratio: float = 0.20,
        ffn_gain: float = 0.02,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")

        hidden_dim = int(hidden_dim) if hidden_dim is not None else int(dim)

        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)

        self.prior_floor = float(prior_floor)
        self.prior_ceiling = float(prior_ceiling)
        self.prior_smoothing = float(prior_smoothing)

        self.recovery_gain = float(recovery_gain)
        self.keep_x_ratio = float(keep_x_ratio)
        self.ffn_gain = float(ffn_gain)

        self.norm_x = nn.LayerNorm(dim)
        self.norm_ref = nn.LayerNorm(dim)
        self.norm_out = nn.LayerNorm(dim)

        fusion_dim = dim * 3  # x, refine, x-refine

        self.prior_head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim, bias=True),
            _build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, 1, bias=True),
        )

        # gate is now effectively prior-anchored, but keep a tiny learned branch for diagnostics
        self.recovery_gate_head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(hidden_dim, 1, bias=True),
            nn.Sigmoid(),
        )

        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=True),
            _build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim, bias=True),
            nn.Dropout(drop),
        )

        self.gamma_ffn = nn.Parameter(torch.ones(1) * self.ffn_gain)

    def _build_target_prior(
        self,
        fusion: torch.Tensor,
        external_prior: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            prior_raw : [B,N,1]
            prior     : [B,N,1]
        """
        prior_raw = torch.sigmoid(self.prior_head(fusion))  # [B,N,1]

        if external_prior is not None:
            ext = external_prior.clamp(0.0, 1.0)
            prior = 0.20 * prior_raw + 0.80 * ext
        else:
            prior = prior_raw

        prior = self.prior_smoothing * prior + (1.0 - self.prior_smoothing) * prior.detach()
        prior = prior.clamp(min=self.prior_floor, max=self.prior_ceiling)
        return prior_raw, prior

    def forward(
        self,
        x: torch.Tensor,
        refine_feat: torch.Tensor,
        target_prior: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        if x.dim() != 3:
            raise ValueError(f"x must be [B, N, C], got {list(x.shape)}")
        if refine_feat.dim() != 3:
            raise ValueError(f"refine_feat must be [B, N, C], got {list(refine_feat.shape)}")

        if x.shape != refine_feat.shape:
            raise ValueError(
                f"x and refine_feat must have same shape, got x={list(x.shape)}, refine={list(refine_feat.shape)}"
            )
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {x.shape[-1]}")

        x_n = self.norm_x(x)
        r_n = self.norm_ref(refine_feat)
        diff = x_n - r_n

        fusion = torch.cat([x_n, r_n, diff], dim=-1)  # [B,N,3C]

        # --------------------------------------------------
        # 1) stable target prior
        # --------------------------------------------------
        prior_raw, prior = self._build_target_prior(fusion, target_prior)
        bg_prior = (1.0 - prior).clamp(0.0, 1.0)

        # --------------------------------------------------
        # 2) prototype direction from backbone feature itself
        # --------------------------------------------------
        x_norm = F.normalize(x_n, dim=-1)

        # target prototype from x using prior weighting
        proto = (x_norm * prior).sum(dim=1, keepdim=True) / (prior.sum(dim=1, keepdim=True) + 1e-6)
        proto = F.normalize(proto, dim=-1)  # [B,1,C]

        # same target direction for all tokens
        target_direction = proto.expand_as(x_norm)

        # mismatch against target direction
        sim = (x_norm * target_direction).sum(dim=-1, keepdim=True)
        sim = sim.clamp(min=-1.0, max=1.0)

        correction_strength = (1.0 - sim).clamp(min=0.0, max=2.0)
        target_recovery_vector = correction_strength * target_direction

        # --------------------------------------------------
        # 3) prior-anchored recovery gate
        # --------------------------------------------------
        learned_gate = self.recovery_gate_head(fusion)     # [B,N,1]
        recovery_gate = 0.10 * learned_gate + 0.90 * prior # strongly prior-driven

        # --------------------------------------------------
        # 4) recovery-dominant output
        # --------------------------------------------------
        # IMPORTANT:
        # - do not let wrong x dominate
        # - keep a small fraction of x only for stability
        recovery_term = self.recovery_gain * recovery_gate * target_recovery_vector

        y = self.keep_x_ratio * x_norm + (1.0 - self.keep_x_ratio) * recovery_term
        y = F.normalize(y, dim=-1)

        # --------------------------------------------------
        # 5) tiny FFN refinement only
        # --------------------------------------------------
        y_n = self.norm_out(y)
        y_ffn = self.ffn(y_n)
        y = y + self.gamma_ffn * prior * y_ffn
        y = F.normalize(y, dim=-1)

        if return_aux:
            # keep probe-compatible keys
            zero_feat = torch.zeros_like(x_n)

            aux: Dict[str, torch.Tensor] = {
                "target_prior_raw": prior_raw,                 # [B,N,1]
                "target_prior": prior,                         # [B,N,1]
                "background_prior": bg_prior,                  # [B,N,1]
                "enhance_feat": zero_feat,                     # dummy for compatibility
                "enhance_gate": torch.zeros_like(x_n),         # dummy for compatibility
                "suppress_feat": zero_feat,                    # dummy for compatibility
                "suppress_gate": torch.zeros_like(x_n),        # dummy for compatibility
                "recovery_gate": recovery_gate,                # [B,N,1]
                "target_recovery_vector": target_recovery_vector,  # [B,N,C]
                "target_proto": proto,                         # [B,1,C]
                "balance_gate": torch.ones_like(x_n),          # dummy for compatibility
                "gamma_enhance": torch.tensor(0.0, device=x.device),
                "gamma_suppress": torch.tensor(0.0, device=x.device),
                "gamma_recovery": torch.tensor(self.recovery_gain, device=x.device),
                "gamma_ffn": self.gamma_ffn.detach(),
            }
            return y, aux

        return y


def build_air_from_config(cfg) -> AIR:
    return AIR(
        dim=cfg.model.embed_dim,
        hidden_dim=getattr(cfg.model, "air_hidden_dim", cfg.model.embed_dim),
        act_layer=getattr(cfg.model, "act_layer", "gelu"),
        drop=getattr(cfg.model, "drop_rate", 0.0),
        prior_floor=getattr(cfg.model, "air_prior_floor", 0.10),
        prior_ceiling=getattr(cfg.model, "air_prior_ceiling", 0.90),
        prior_smoothing=getattr(cfg.model, "air_prior_smoothing", 0.85),
        recovery_gain=getattr(cfg.model, "air_recovery_gain", 1.00),
        keep_x_ratio=getattr(cfg.model, "air_keep_x_ratio", 0.20),
        ffn_gain=getattr(cfg.model, "air_ffn_gain", 0.02),
    )