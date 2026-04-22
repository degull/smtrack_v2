from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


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


class TargetAwareInterpolator(nn.Module):
    """
    Interpolation-style updater.

    Instead of:
        x <- x + small_delta

    Use:
        x <- (1-alpha) * x + alpha * candidate

    where alpha is stronger on target tokens and very weak on background tokens.
    """

    def __init__(
        self,
        target_gain: float,
        background_gain: float,
        max_alpha: float,
    ) -> None:
        super().__init__()
        self.target_gain = float(target_gain)
        self.background_gain = float(background_gain)
        self.max_alpha = float(max_alpha)

    def forward(
        self,
        base: torch.Tensor,
        candidate: torch.Tensor,
        target_route: torch.Tensor,
        background_route: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = (
            self.target_gain * target_route
            + self.background_gain * background_route
        ).clamp(0.0, self.max_alpha)

        out = (1.0 - alpha) * base + alpha * candidate
        return out, alpha


class TargetPreservingBackboneBlock(nn.Module):
    """
    Backbone block with real target-aware interpolation.

    Main idea:
      1) build target/background prior
      2) do state update with interpolation, not tiny residual
      3) do FFN update with interpolation, not tiny residual
      4) directly suppress background route
      5) strongly anchor output back to target prototype / TGSN-preserved input
    """

    def __init__(
        self,
        dim: int,
        state_dim: int,
        mlp_ratio: float = 4.0,
        act_layer: str = "gelu",
        drop: float = 0.0,

        target_prior_scale: float = 1.0,
        target_prior_power: float = 1.10,
        target_floor: float = 0.15,
        background_floor: float = 0.10,

        prior_fusion_alpha: float = 0.45,
        prior_min: float = 0.10,
        prior_max: float = 0.90,
        prior_smoothing: float = 0.80,

        tgsn_anchor_alpha: float = 0.65,
        tgsn_anchor_threshold: float = 0.50,
        tgsn_anchor_min_strength: float = 0.20,

        state_gate_scale: float = 1.0,
        residual_gate_scale: float = 1.0,

        target_gain: float = 0.04,
        background_suppress_gain: float = 0.01,
        prototype_align_gain: float = 0.03,

        min_token_keep_ratio: float = 0.97,
        state_residual_keep_ratio: float = 0.97,

        state_update_gain: float = 0.18,
        ffn_update_gain: float = 0.25,

        use_target_residual_anchor: bool = True,
        target_residual_anchor_gain: float = 0.40,

        use_prior_gated_state_update: bool = True,
        prior_gated_state_min_scale: float = 0.25,

        use_target_masked_ffn: bool = True,
        target_masked_ffn_gain: float = 0.12,

        prototype_align_residual: bool = True,

        use_output_target_correction: bool = True,
        output_target_gain: float = 0.35,
        output_background_suppress_gain: float = 0.10,
        output_anchor_gain: float = 0.30,
        output_proto_align_gain: float = 0.30,

        output_input_mix_gain: float = 0.70,
        output_proto_mix_gain: float = 0.80,
        output_feat_mix_gain: float = 0.20,
        output_hard_anchor_gain: float = 0.50,
        output_bg_vector_suppress_gain: float = 0.10,
    ) -> None:
        super().__init__()

        self.dim = int(dim)
        self.state_dim = int(state_dim)

        self.target_prior_scale = float(target_prior_scale)
        self.target_prior_power = float(target_prior_power)
        self.target_floor = float(target_floor)
        self.background_floor = float(background_floor)

        self.prior_fusion_alpha = float(prior_fusion_alpha)
        self.prior_min = float(prior_min)
        self.prior_max = float(prior_max)
        self.prior_smoothing = float(prior_smoothing)

        self.tgsn_anchor_alpha = float(tgsn_anchor_alpha)
        self.tgsn_anchor_threshold = float(tgsn_anchor_threshold)
        self.tgsn_anchor_min_strength = float(tgsn_anchor_min_strength)

        self.state_gate_scale = float(state_gate_scale)
        self.residual_gate_scale = float(residual_gate_scale)

        self.target_gain = float(target_gain)
        self.background_suppress_gain = float(background_suppress_gain)
        self.prototype_align_gain = float(prototype_align_gain)

        self.min_token_keep_ratio = float(min_token_keep_ratio)
        self.state_residual_keep_ratio = float(state_residual_keep_ratio)

        self.state_update_gain = float(state_update_gain)
        self.ffn_update_gain = float(ffn_update_gain)

        self.use_target_residual_anchor = bool(use_target_residual_anchor)
        self.target_residual_anchor_gain = float(target_residual_anchor_gain)

        self.use_prior_gated_state_update = bool(use_prior_gated_state_update)
        self.prior_gated_state_min_scale = float(prior_gated_state_min_scale)

        self.use_target_masked_ffn = bool(use_target_masked_ffn)
        self.target_masked_ffn_gain = float(target_masked_ffn_gain)

        self.prototype_align_residual = bool(prototype_align_residual)

        self.use_output_target_correction = bool(use_output_target_correction)
        self.output_target_gain = float(output_target_gain)
        self.output_background_suppress_gain = float(output_background_suppress_gain)
        self.output_anchor_gain = float(output_anchor_gain)
        self.output_proto_align_gain = float(output_proto_align_gain)

        self.output_input_mix_gain = float(output_input_mix_gain)
        self.output_proto_mix_gain = float(output_proto_mix_gain)
        self.output_feat_mix_gain = float(output_feat_mix_gain)
        self.output_hard_anchor_gain = float(output_hard_anchor_gain)
        self.output_bg_vector_suppress_gain = float(output_bg_vector_suppress_gain)

        hidden_dim = int(dim * mlp_ratio)

        self.norm_x = nn.LayerNorm(dim)
        self.norm_mid = nn.LayerNorm(dim)
        self.norm_out = nn.LayerNorm(dim)
        self.norm_corr = nn.LayerNorm(dim)

        self.target_prior_head = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(dim, 1, bias=True),
        )
        self.background_prior_head = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(dim, 1, bias=True),
        )

        self.state_in_proj = nn.Linear(dim, state_dim, bias=True)
        self.state_prev_proj = nn.Linear(state_dim, state_dim, bias=True)
        self.state_gate_head = nn.Sequential(
            nn.Linear(dim + state_dim, state_dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(state_dim, state_dim, bias=True),
        )
        self.state_out_proj = nn.Linear(state_dim, dim, bias=True)

        self.target_proj = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(dim, dim, bias=True),
        )
        self.target_gate_head = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(dim, dim, bias=True),
        )

        self.background_proj = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(dim, dim, bias=True),
        )
        self.background_gate_head = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(dim, dim, bias=True),
        )

        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=True),
            _build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim, bias=True),
            nn.Dropout(drop),
        )

        self.output_target_proj = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(dim, dim, bias=True),
        )
        self.output_target_gate = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(dim, dim, bias=True),
        )
        self.output_background_gate = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            _build_activation(act_layer),
            nn.Linear(dim, dim, bias=True),
        )

        self.gamma_state = nn.Parameter(torch.ones(1))
        self.gamma_target = nn.Parameter(torch.ones(1))
        self.gamma_bg = nn.Parameter(torch.ones(1))
        self.gamma_ffn = nn.Parameter(torch.ones(1))

        self.state_interpolator = TargetAwareInterpolator(
            target_gain=self.state_update_gain,
            background_gain=0.02,
            max_alpha=0.45,
        )
        self.ffn_interpolator = TargetAwareInterpolator(
            target_gain=self.ffn_update_gain,
            background_gain=0.03,
            max_alpha=0.60,
        )

    def _build_target_prior(
        self,
        x_norm: torch.Tensor,
        tgsn_prior: Optional[torch.Tensor],
        prev_target_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        target_prior_raw = torch.sigmoid(self.target_prior_head(x_norm))
        target_prior = target_prior_raw.pow(self.target_prior_power)
        target_prior = (target_prior * self.target_prior_scale).clamp(0.0, 1.0)

        if tgsn_prior is not None:
            tgsn_prior = tgsn_prior.clamp(0.0, 1.0)
            fused = (1.0 - self.prior_fusion_alpha) * target_prior + self.prior_fusion_alpha * tgsn_prior

            strong_mask = (tgsn_prior >= self.tgsn_anchor_threshold).float()
            anchored = torch.maximum(fused, self.tgsn_anchor_alpha * tgsn_prior)

            target_prior = strong_mask * anchored + (1.0 - strong_mask) * fused
            target_prior = torch.maximum(target_prior, self.tgsn_anchor_min_strength * tgsn_prior)

        if prev_target_prior is not None:
            target_prior = self.prior_smoothing * prev_target_prior + (1.0 - self.prior_smoothing) * target_prior

        target_prior = target_prior.clamp(min=self.prior_min, max=self.prior_max)
        return target_prior_raw, target_prior

    def _build_background_prior(
        self,
        x_norm: torch.Tensor,
        target_prior: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        background_prior_raw = torch.sigmoid(self.background_prior_head(x_norm))
        background_prior = background_prior_raw * (1.0 - target_prior.detach())
        background_prior = background_prior.clamp(min=self.prior_min, max=self.prior_max)
        return background_prior_raw, background_prior

    def forward(
        self,
        x: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
        tgsn_prior: Optional[torch.Tensor] = None,
        prev_target_prior: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        if x.dim() != 3:
            raise ValueError(f"x must be [B, N, C], got {list(x.shape)}")

        B, N, C = x.shape
        if C != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {C}")

        x_in = x
        x_norm = self.norm_x(x)

        # priors
        target_prior_raw, target_prior = self._build_target_prior(
            x_norm=x_norm,
            tgsn_prior=tgsn_prior,
            prev_target_prior=prev_target_prior,
        )
        background_prior_raw, background_prior = self._build_background_prior(
            x_norm=x_norm,
            target_prior=target_prior,
        )

        target_weight = (self.target_floor + (1.0 - self.target_floor) * target_prior).clamp(0.0, 1.0)
        background_weight = (self.background_floor + (1.0 - self.background_floor) * background_prior).clamp(0.0, 1.0)

        denom = (target_weight + background_weight).clamp(min=1e-6)
        target_route = target_weight / denom
        background_route = background_weight / denom

        # state update
        if h_prev is None:
            h_prev = x.new_zeros(B, N, self.state_dim)
        else:
            if h_prev.shape != (B, N, self.state_dim):
                raise ValueError(
                    f"h_prev must be [B, N, H]={B,N,self.state_dim}, got {list(h_prev.shape)}"
                )

        state_input = self.state_in_proj(x_norm)
        state_prev = self.state_prev_proj(h_prev)
        state_candidate = torch.tanh(state_input + state_prev)

        gate_input = torch.cat([x_norm, h_prev], dim=-1)
        state_gate = torch.sigmoid(self.state_gate_head(gate_input))
        state_gate = (state_gate * self.state_gate_scale).clamp(0.0, 1.0)

        raw_delta_h = state_gate * (state_candidate - h_prev)

        if self.use_prior_gated_state_update:
            target_scale = self.prior_gated_state_min_scale + (1.0 - self.prior_gated_state_min_scale) * target_route
            background_scale = 1.0 - 0.90 * background_route
            delta_h = raw_delta_h * target_scale * background_scale
        else:
            delta_h = raw_delta_h

        h_next = h_prev + delta_h
        state_delta = self.state_out_proj(h_next - h_prev)

        state_candidate_feat = self.state_residual_keep_ratio * x_in + self.gamma_state * state_delta
        x_state, alpha_state = self.state_interpolator(
            base=self.state_residual_keep_ratio * x_in,
            candidate=state_candidate_feat,
            target_route=target_route,
            background_route=background_route,
        )

        # stronger direct background suppression
        x_state = x_state * (1.0 - 0.35 * background_route)

        # target enhance / background suppress
        x_mid = self.norm_mid(x_state)

        target_feat = self.target_proj(x_mid)
        target_gate = torch.sigmoid(self.target_gate_head(x_mid))
        target_gate = (target_gate * self.residual_gate_scale).clamp(0.0, 1.0)

        background_feat = self.background_proj(x_mid)
        background_gate = torch.sigmoid(self.background_gate_head(x_mid))
        background_gate = (background_gate * self.residual_gate_scale).clamp(0.0, 1.0)

        x_target = x_state + self.gamma_target * self.target_gain * target_gate * target_route * target_feat
        x_bg_supp = x_target - self.gamma_bg * (self.background_suppress_gain + 0.08) * background_gate * background_route * background_feat

        # prototype alignment + anchor
        proto = (x_bg_supp * target_prior).sum(dim=1, keepdim=True) / (target_prior.sum(dim=1, keepdim=True) + 1e-6)
        proto = F.normalize(proto, dim=-1)

        proto_align = self.prototype_align_gain * target_route * (proto - x_bg_supp)
        if self.prototype_align_residual:
            x_bg_supp = x_bg_supp + proto_align

        if self.use_target_residual_anchor:
            x_bg_supp = x_bg_supp + self.target_residual_anchor_gain * target_route * (x_in - x_bg_supp)

        x_bg_supp = self.min_token_keep_ratio * x_in + (1.0 - self.min_token_keep_ratio) * x_bg_supp
        x_bg_supp = x_bg_supp * (1.0 - 0.40 * background_route)

        # FFN
        x_ffn_in = self.norm_out(x_bg_supp)
        x_ffn_delta = self.ffn(x_ffn_in)

        if self.use_target_masked_ffn:
            ffn_target_scale = (1.0 - self.target_masked_ffn_gain) + self.target_masked_ffn_gain * target_route
            ffn_background_scale = 1.0 - 0.90 * background_route
            x_ffn_delta = x_ffn_delta * ffn_target_scale * ffn_background_scale

        ffn_candidate = x_bg_supp + self.gamma_ffn * x_ffn_delta
        x_pre_out, alpha_ffn = self.ffn_interpolator(
            base=x_bg_supp,
            candidate=ffn_candidate,
            target_route=target_route,
            background_route=background_route,
        )

        x_pre_out = x_pre_out * (1.0 - 0.55 * background_route)

        # output correction
        x_corr = self.norm_corr(x_pre_out)

        out_target_feat = self.output_target_proj(x_corr)
        out_target_gate = torch.sigmoid(self.output_target_gate(x_corr))
        out_background_gate = torch.sigmoid(self.output_background_gate(x_corr))

        learned_target_ref = out_target_gate * out_target_feat
        stable_target_ref = (
            self.output_input_mix_gain * x_in
            + self.output_proto_mix_gain * proto
            + self.output_feat_mix_gain * learned_target_ref
        )

        x_out = x_pre_out

        if self.use_output_target_correction:
            alpha_t = (self.output_target_gain * target_route).clamp(0.0, 1.0)
            x_out = x_out + alpha_t * (stable_target_ref - x_out)

            alpha_p = (self.output_proto_align_gain * target_route).clamp(0.0, 0.90)
            x_out = x_out + alpha_p * (proto - x_out)

            bg_vec = out_background_gate * x_corr
            alpha_bg_vec = (self.output_bg_vector_suppress_gain * background_route).clamp(0.0, 0.70)
            x_out = x_out - alpha_bg_vec * bg_vec

            x_out = x_out * (1.0 - 0.55 * background_route)

            bg_scale = (
                1.0 - self.output_background_suppress_gain * background_route * out_background_gate
            ).clamp(0.35, 1.0)
            x_out = x_out * bg_scale

            alpha_a = (self.output_anchor_gain * target_route).clamp(0.0, 0.90)
            x_out = x_out + alpha_a * (x_in - x_out)

            alpha_h = (self.output_hard_anchor_gain * target_route).clamp(0.0, 0.98)
            hard_ref = 0.5 * x_in + 0.5 * proto
            x_out = x_out + alpha_h * (hard_ref - x_out)

        if return_aux:
            aux = {
                "target_prior_raw": target_prior_raw,
                "target_prior": target_prior,
                "background_prior_raw": background_prior_raw,
                "background_prior": background_prior,
                "target_weight": target_weight,
                "background_weight": background_weight,
                "target_route": target_route,
                "background_route": background_route,
                "state_gate": state_gate,
                "raw_delta_h": raw_delta_h,
                "delta_h": delta_h,
                "state_candidate": state_candidate,
                "state_delta": state_delta,
                "target_feat": target_feat,
                "target_gate": target_gate,
                "background_feat": background_feat,
                "background_gate": background_gate,
                "target_proto": proto,
                "proto_align": proto_align,
                "out_target_feat": out_target_feat,
                "out_target_gate": out_target_gate,
                "out_background_gate": out_background_gate,
                "learned_target_ref": learned_target_ref,
                "stable_target_ref": stable_target_ref,
                "x_state": x_state,
                "x_bg_supp": x_bg_supp,
                "x_pre_out": x_pre_out,
                "x_out": x_out,
                "alpha_state": alpha_state,
                "alpha_ffn": alpha_ffn,
            }
            return x_out, h_next, aux

        return x_out, h_next


class SASMBackbone(nn.Module):
    """
    Target-preserving SASM backbone with interpolation updates.
    """

    def __init__(
        self,
        dim: int = 256,
        num_blocks: int = 6,
        state_dim: int = 256,
        mlp_ratio: float = 4.0,
        act_layer: str = "gelu",
        drop: float = 0.0,

        target_prior_scale: float = 1.0,
        target_prior_power: float = 1.10,
        target_floor: float = 0.15,
        background_floor: float = 0.10,

        prior_fusion_alpha: float = 0.45,
        prior_min: float = 0.10,
        prior_max: float = 0.90,
        prior_smoothing: float = 0.80,

        tgsn_anchor_alpha: float = 0.65,
        tgsn_anchor_threshold: float = 0.50,
        tgsn_anchor_min_strength: float = 0.20,

        state_gate_scale: float = 1.0,
        residual_gate_scale: float = 1.0,

        target_gain: float = 0.04,
        background_suppress_gain: float = 0.01,
        prototype_align_gain: float = 0.03,

        min_token_keep_ratio: float = 0.97,
        state_residual_keep_ratio: float = 0.97,

        state_update_gain: float = 0.18,
        ffn_update_gain: float = 0.25,

        use_target_residual_anchor: bool = True,
        target_residual_anchor_gain: float = 0.40,

        use_prior_gated_state_update: bool = True,
        prior_gated_state_min_scale: float = 0.25,

        use_target_masked_ffn: bool = True,
        target_masked_ffn_gain: float = 0.12,

        prototype_align_residual: bool = True,

        use_output_target_correction: bool = True,
        output_target_gain: float = 0.35,
        output_background_suppress_gain: float = 0.10,
        output_anchor_gain: float = 0.30,
        output_proto_align_gain: float = 0.30,

        output_input_mix_gain: float = 0.70,
        output_proto_mix_gain: float = 0.80,
        output_feat_mix_gain: float = 0.20,
        output_hard_anchor_gain: float = 0.50,
        output_bg_vector_suppress_gain: float = 0.10,
    ) -> None:
        super().__init__()

        self.dim = int(dim)
        self.num_blocks = int(num_blocks)
        self.state_dim = int(state_dim)

        print(
            "[Backbone] interpolation-replacement redesign | "
            f"state_gain={state_update_gain:.4f} | "
            f"target_gain={target_gain:.4f} | "
            f"ffn_gain={ffn_update_gain:.4f} | "
            f"anchor_gain={target_residual_anchor_gain:.4f} | "
            f"out_gain={output_target_gain:.4f} | "
            f"hard_anchor={output_hard_anchor_gain:.4f}"
        )

        self.blocks = nn.ModuleList(
            [
                TargetPreservingBackboneBlock(
                    dim=dim,
                    state_dim=state_dim,
                    mlp_ratio=mlp_ratio,
                    act_layer=act_layer,
                    drop=drop,
                    target_prior_scale=target_prior_scale,
                    target_prior_power=target_prior_power,
                    target_floor=target_floor,
                    background_floor=background_floor,
                    prior_fusion_alpha=prior_fusion_alpha,
                    prior_min=prior_min,
                    prior_max=prior_max,
                    prior_smoothing=prior_smoothing,
                    tgsn_anchor_alpha=tgsn_anchor_alpha,
                    tgsn_anchor_threshold=tgsn_anchor_threshold,
                    tgsn_anchor_min_strength=tgsn_anchor_min_strength,
                    state_gate_scale=state_gate_scale,
                    residual_gate_scale=residual_gate_scale,
                    target_gain=target_gain,
                    background_suppress_gain=background_suppress_gain,
                    prototype_align_gain=prototype_align_gain,
                    min_token_keep_ratio=min_token_keep_ratio,
                    state_residual_keep_ratio=state_residual_keep_ratio,
                    state_update_gain=state_update_gain,
                    ffn_update_gain=ffn_update_gain,
                    use_target_residual_anchor=use_target_residual_anchor,
                    target_residual_anchor_gain=target_residual_anchor_gain,
                    use_prior_gated_state_update=use_prior_gated_state_update,
                    prior_gated_state_min_scale=prior_gated_state_min_scale,
                    use_target_masked_ffn=use_target_masked_ffn,
                    target_masked_ffn_gain=target_masked_ffn_gain,
                    prototype_align_residual=prototype_align_residual,
                    use_output_target_correction=use_output_target_correction,
                    output_target_gain=output_target_gain,
                    output_background_suppress_gain=output_background_suppress_gain,
                    output_anchor_gain=output_anchor_gain,
                    output_proto_align_gain=output_proto_align_gain,
                    output_input_mix_gain=output_input_mix_gain,
                    output_proto_mix_gain=output_proto_mix_gain,
                    output_feat_mix_gain=output_feat_mix_gain,
                    output_hard_anchor_gain=output_hard_anchor_gain,
                    output_bg_vector_suppress_gain=output_bg_vector_suppress_gain,
                )
                for _ in range(num_blocks)
            ]
        )
        self.out_norm = nn.LayerNorm(dim)

    def init_state_list(
        self,
        batch_size: int,
        num_tokens: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> List[torch.Tensor]:
        return [
            torch.zeros(batch_size, num_tokens, self.state_dim, device=device, dtype=dtype)
            for _ in range(self.num_blocks)
        ]

    def forward(
        self,
        x: torch.Tensor,
        h_prev_list: Optional[List[torch.Tensor]] = None,
        tgsn_prior: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        if x.dim() != 3:
            raise ValueError(f"x must be [B, N, C], got {list(x.shape)}")

        B, N, C = x.shape
        if C != self.dim:
            raise ValueError(f"Expected input dim={self.dim}, got {C}")

        if h_prev_list is None:
            h_prev_list = self.init_state_list(
                batch_size=B,
                num_tokens=N,
                device=x.device,
                dtype=x.dtype,
            )
        else:
            if len(h_prev_list) != self.num_blocks:
                raise ValueError(
                    f"h_prev_list length must be {self.num_blocks}, got {len(h_prev_list)}"
                )

        block_outputs: List[torch.Tensor] = []
        block_aux_list: List[Dict[str, torch.Tensor]] = []
        h_next_list: List[torch.Tensor] = []

        y = x
        prev_target_prior = None
        final_target_prior = None
        final_background_prior = None
        final_target_route = None
        final_background_route = None

        for i, block in enumerate(self.blocks):
            y, h_next, block_aux = block(
                y,
                h_prev=h_prev_list[i],
                tgsn_prior=tgsn_prior,
                prev_target_prior=prev_target_prior,
                return_aux=True,
            )
            block_outputs.append(y)
            block_aux_list.append(block_aux)
            h_next_list.append(h_next)

            prev_target_prior = block_aux["target_prior"].detach()
            final_target_prior = block_aux["target_prior"]
            final_background_prior = block_aux["background_prior"]
            final_target_route = block_aux["target_route"]
            final_background_route = block_aux["background_route"]

        y = self.out_norm(y)

        if return_aux:
            aux = {
                "block_outputs": block_outputs,
                "block_aux_list": block_aux_list,
                "final_target_prior": final_target_prior,
                "final_background_prior": final_background_prior,
                "final_target_route": final_target_route,
                "final_background_route": final_background_route,
            }
            return y, h_next_list, aux

        return y, h_next_list


def build_sasm_backbone_from_config(cfg) -> SASMBackbone:
    return SASMBackbone(
        dim=cfg.model.embed_dim,
        num_blocks=cfg.model.num_sasm_blocks,
        state_dim=cfg.model.hidden_dim,
        mlp_ratio=getattr(cfg.model, "mlp_ratio", 4.0),
        act_layer=getattr(cfg.model, "act_layer", "gelu"),
        drop=getattr(cfg.model, "drop_rate", 0.0),

        target_prior_scale=getattr(cfg.model, "backbone_target_prior_scale", 1.0),
        target_prior_power=getattr(cfg.model, "backbone_target_prior_power", 1.10),
        target_floor=getattr(cfg.model, "backbone_target_floor", 0.15),
        background_floor=getattr(cfg.model, "backbone_background_floor", 0.10),

        prior_fusion_alpha=getattr(cfg.model, "backbone_prior_fusion_alpha", 0.45),
        prior_min=getattr(cfg.model, "backbone_prior_min", 0.10),
        prior_max=getattr(cfg.model, "backbone_prior_max", 0.90),
        prior_smoothing=getattr(cfg.model, "backbone_prior_smoothing", 0.80),

        tgsn_anchor_alpha=getattr(cfg.model, "backbone_tgsn_anchor_alpha", 0.65),
        tgsn_anchor_threshold=getattr(cfg.model, "backbone_tgsn_anchor_threshold", 0.50),
        tgsn_anchor_min_strength=getattr(cfg.model, "backbone_tgsn_anchor_min_strength", 0.20),

        state_gate_scale=getattr(cfg.model, "backbone_state_gate_scale", 1.0),
        residual_gate_scale=getattr(cfg.model, "backbone_residual_gate_scale", 1.0),

        target_gain=getattr(cfg.model, "backbone_target_gain", 0.04),
        background_suppress_gain=getattr(cfg.model, "backbone_background_suppress_gain", 0.01),
        prototype_align_gain=getattr(cfg.model, "backbone_prototype_align_gain", 0.03),

        min_token_keep_ratio=getattr(cfg.model, "backbone_min_token_keep_ratio", 0.97),
        state_residual_keep_ratio=getattr(cfg.model, "backbone_state_residual_keep_ratio", 0.97),

        state_update_gain=getattr(cfg.model, "backbone_state_update_gain", 0.18),
        ffn_update_gain=getattr(cfg.model, "backbone_ffn_update_gain", 0.25),

        use_target_residual_anchor=getattr(cfg.model, "backbone_use_target_residual_anchor", True),
        target_residual_anchor_gain=getattr(cfg.model, "backbone_target_residual_anchor_gain", 0.40),

        use_prior_gated_state_update=getattr(cfg.model, "backbone_use_prior_gated_state_update", True),
        prior_gated_state_min_scale=getattr(cfg.model, "backbone_prior_gated_state_min_scale", 0.25),

        use_target_masked_ffn=getattr(cfg.model, "backbone_use_target_masked_ffn", True),
        target_masked_ffn_gain=getattr(cfg.model, "backbone_target_masked_ffn_gain", 0.12),

        prototype_align_residual=getattr(cfg.model, "backbone_prototype_align_residual", True),

        use_output_target_correction=getattr(cfg.model, "backbone_use_output_target_correction", True),
        output_target_gain=getattr(cfg.model, "backbone_output_target_gain", 0.35),
        output_background_suppress_gain=getattr(cfg.model, "backbone_output_background_suppress_gain", 0.10),
        output_anchor_gain=getattr(cfg.model, "backbone_output_anchor_gain", 0.30),
        output_proto_align_gain=getattr(cfg.model, "backbone_output_proto_align_gain", 0.30),

        output_input_mix_gain=getattr(cfg.model, "backbone_output_input_mix_gain", 0.70),
        output_proto_mix_gain=getattr(cfg.model, "backbone_output_proto_mix_gain", 0.80),
        output_feat_mix_gain=getattr(cfg.model, "backbone_output_feat_mix_gain", 0.20),
        output_hard_anchor_gain=getattr(cfg.model, "backbone_output_hard_anchor_gain", 0.50),
        output_bg_vector_suppress_gain=getattr(cfg.model, "backbone_output_bg_vector_suppress_gain", 0.10),
    )


if __name__ == "__main__":
    from configs.default import get_config

    cfg = get_config()
    model = build_sasm_backbone_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    tgsn_prior = torch.rand(2, 256, 1)

    y, h_next_list, aux = model(
        x,
        h_prev_list=None,
        tgsn_prior=tgsn_prior,
        return_aux=True,
    )

    print("=== SASMBackbone Sanity Check ===")
    print("input        :", x.shape)
    print("output       :", y.shape)
    print("num states   :", len(h_next_list))
    print("state shape  :", h_next_list[0].shape)
    print("num blocks   :", len(aux["block_outputs"]))
    print("final prior  :", aux["final_target_prior"].shape if aux["final_target_prior"] is not None else None)