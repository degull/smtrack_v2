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


class TGSNV3(nn.Module):
    """
    TGSN v3 - target-definition focused version

    목표:
      1) template에서 target-like prototype을 더 잘 만들기
      2) template 내부 background-like prototype도 함께 만들기
      3) search token이 positive target과는 가깝고 background와는 멀어지도록
         similarity를 contrastive하게 구성하기
      4) visualization/debugging을 위한 aux 출력 제공
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: int | None = None,
        topk: int = 4,
        temperature: float = 0.7,
        attn_sharpen: float = 0.4,
        act_layer: str = "gelu",
        qkv_bias: bool = True,
        proj_drop: float = 0.0,
        use_gate: bool = True,
        gamma_init: float = 0.1,
        gate_scale: float = 5.0,
        gate_power: float = 2.0,
        context_gain: float = 0.25,
        token_energy_suppress: bool = True,
        energy_min_denom: float = 1.0,
        center_bias: float = 3.0,
        score_center_bias: float = 0.5,
        template_center_bias: float = 1.0,
        score_scale_init: float = 8.0,
        bg_proto_weight: float = 0.35,
        sim_blend: float = 0.65,
        bg_blend: float = 0.35,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if topk <= 0:
            raise ValueError(f"topk must be > 0, got {topk}")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if attn_sharpen <= 0:
            raise ValueError(f"attn_sharpen must be > 0, got {attn_sharpen}")
        if gate_scale <= 0:
            raise ValueError(f"gate_scale must be > 0, got {gate_scale}")
        if gate_power <= 0:
            raise ValueError(f"gate_power must be > 0, got {gate_power}")
        if energy_min_denom <= 0:
            raise ValueError(f"energy_min_denom must be > 0, got {energy_min_denom}")
        if center_bias < 0:
            raise ValueError(f"center_bias must be >= 0, got {center_bias}")
        if score_center_bias < 0:
            raise ValueError(f"score_center_bias must be >= 0, got {score_center_bias}")
        if template_center_bias < 0:
            raise ValueError(f"template_center_bias must be >= 0, got {template_center_bias}")
        if score_scale_init <= 0:
            raise ValueError(f"score_scale_init must be > 0, got {score_scale_init}")

        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else int(dim)

        self.topk = int(topk)
        self.temperature = float(temperature)
        self.attn_sharpen = float(attn_sharpen)

        self.use_gate = bool(use_gate)

        self.gate_scale = float(gate_scale)
        self.gate_power = float(gate_power)
        self.context_gain = float(context_gain)

        self.token_energy_suppress = bool(token_energy_suppress)
        self.energy_min_denom = float(energy_min_denom)

        self.center_bias = float(center_bias)
        self.score_center_bias = float(score_center_bias)
        self.template_center_bias = float(template_center_bias)

        self.bg_proto_weight = float(bg_proto_weight)
        self.sim_blend = float(sim_blend)
        self.bg_blend = float(bg_blend)

        self.template_norm = nn.LayerNorm(self.dim)
        self.search_norm = nn.LayerNorm(self.dim)

        self.q_proj = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=qkv_bias)

        self.proto_proj = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.bg_proto_proj = nn.Linear(self.dim, self.dim, bias=qkv_bias)

        self.template_score_proj = nn.Linear(self.dim, 1, bias=True)
        self.log_score_scale = nn.Parameter(torch.log(torch.tensor(float(score_scale_init))))
        self.gate_bias = nn.Parameter(torch.zeros(1))

        fusion_dim = self.dim * 4  # z_s, context, pos_proto, bg_proto

        self.channel_gate = nn.Sequential(
            nn.Linear(fusion_dim, self.hidden_dim, bias=True),
            _build_activation(act_layer),
            nn.Dropout(proj_drop),
            nn.Linear(self.hidden_dim, self.dim, bias=True),
            nn.Sigmoid(),
        )

        self.refine_mlp = nn.Sequential(
            nn.Linear(fusion_dim, self.hidden_dim, bias=True),
            _build_activation(act_layer),
            nn.Dropout(proj_drop),
            nn.Linear(self.hidden_dim, self.dim, bias=True),
        )

        self.out_drop = nn.Dropout(proj_drop)
        self.gamma = nn.Parameter(torch.ones(1) * float(gamma_init))

    def _build_grid_center_weight(
        self,
        num_tokens: int,
        device: torch.device,
        dtype: torch.dtype,
        bias_strength: float,
    ) -> torch.Tensor:
        grid = int(round(num_tokens ** 0.5))
        if grid * grid != num_tokens:
            return torch.ones(1, num_tokens, 1, device=device, dtype=dtype)

        ys = torch.linspace(0.0, 1.0, steps=grid, device=device, dtype=dtype)
        xs = torch.linspace(0.0, 1.0, steps=grid, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        dist2 = (yy - 0.5) ** 2 + (xx - 0.5) ** 2
        weight = torch.exp(-bias_strength * dist2).reshape(1, num_tokens, 1)
        return weight

    def _compute_token_energy(self, z_s: torch.Tensor) -> torch.Tensor:
        token_energy = z_s.norm(dim=-1, keepdim=True)
        token_energy_mean = token_energy.mean(dim=1, keepdim=True).clamp(min=1e-6)
        return token_energy / token_energy_mean

    def _build_weighted_template_prototypes(
        self,
        z_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            pos_proto: [B, C]
            bg_proto : [B, C]
            template_weights: [B, Nt, 1]
        """
        learned_scores = self.template_score_proj(z_t)  # [B, Nt, 1]

        center_weight = self._build_grid_center_weight(
            num_tokens=z_t.shape[1],
            device=z_t.device,
            dtype=z_t.dtype,
            bias_strength=self.template_center_bias,
        )  # [1, Nt, 1]

        combined_scores = learned_scores + center_weight.log()
        template_weights = F.softmax(combined_scores, dim=1)  # [B, Nt, 1]

        pos_proto = (template_weights * z_t).sum(dim=1)  # [B, C]

        bg_weights = (1.0 - template_weights).clamp(min=0.0)
        bg_weights = bg_weights / bg_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        bg_proto = (bg_weights * z_t).sum(dim=1)  # [B, C]

        return pos_proto, bg_proto, template_weights

    def _build_semi_hard_topk_attention(
        self,
        scores: torch.Tensor,
        topk: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, Nt = scores.shape
        k = min(int(topk), int(Nt))

        topk_scores, topk_indices = torch.topk(scores, k=k, dim=-1)  # [B, Ns, K]
        topk_attn = F.softmax(topk_scores / self.attn_sharpen, dim=-1)

        attn = torch.zeros_like(scores)
        attn.scatter_(-1, topk_indices, topk_attn)
        return attn, topk_indices

    def forward(
        self,
        template_tokens: torch.Tensor,
        search_tokens: torch.Tensor,
        return_aux: bool = False,
    ):
        if template_tokens.dim() != 3:
            raise ValueError(f"template_tokens must be [B, Nt, C], got {list(template_tokens.shape)}")
        if search_tokens.dim() != 3:
            raise ValueError(f"search_tokens must be [B, Ns, C], got {list(search_tokens.shape)}")

        Bt, Nt, Ct = template_tokens.shape
        Bs, Ns, Cs = search_tokens.shape

        if Bt != Bs:
            raise ValueError(f"Batch mismatch: template={Bt}, search={Bs}")
        if Ct != self.dim or Cs != self.dim:
            raise ValueError(
                f"Channel mismatch: expected dim={self.dim}, got template={Ct}, search={Cs}"
            )

        z_t = self.template_norm(template_tokens)  # [B, Nt, C]
        z_s = self.search_norm(search_tokens)      # [B, Ns, C]

        pos_proto, bg_proto, template_weights = self._build_weighted_template_prototypes(z_t)

        pos_proto_proj = self.proto_proj(pos_proto)  # [B, C]
        bg_proto_proj = self.bg_proto_proj(bg_proto)  # [B, C]

        pos_proto_expand = pos_proto_proj.unsqueeze(1).expand(-1, Ns, -1)  # [B, Ns, C]
        bg_proto_expand = bg_proto_proj.unsqueeze(1).expand(-1, Ns, -1)    # [B, Ns, C]

        q = F.normalize(self.q_proj(z_s), dim=-1)  # [B, Ns, C]
        k = F.normalize(self.k_proj(z_t), dim=-1)  # [B, Nt, C]
        v = self.v_proj(z_t)                       # [B, Nt, C]

        score_scale = self.log_score_scale.exp().clamp(min=1.0, max=50.0)
        raw_scores = torch.matmul(q, k.transpose(-1, -2)) * (score_scale / self.temperature)  # [B, Ns, Nt]

        score_center_prior = self._build_grid_center_weight(
            num_tokens=Ns,
            device=search_tokens.device,
            dtype=search_tokens.dtype,
            bias_strength=self.center_bias,
        )  # [1, Ns, 1]

        scores = raw_scores + self.score_center_bias * score_center_prior
        attn, topk_indices = self._build_semi_hard_topk_attention(scores, self.topk)

        context = torch.matmul(attn, v)  # [B, Ns, C]

        aggregated_similarity = (attn * scores).sum(dim=-1, keepdim=True)  # [B, Ns, 1]

        pos_proto_norm = F.normalize(pos_proto_proj, dim=-1).unsqueeze(1)  # [B,1,C]
        bg_proto_norm = F.normalize(bg_proto_proj, dim=-1).unsqueeze(1)    # [B,1,C]

        pos_similarity = (q * pos_proto_norm).sum(dim=-1, keepdim=True)  # [B, Ns, 1]
        bg_similarity = (q * bg_proto_norm).sum(dim=-1, keepdim=True)    # [B, Ns, 1]

        contrastive_similarity = aggregated_similarity - self.bg_blend * bg_similarity
        similarity = self.sim_blend * aggregated_similarity + (1.0 - self.sim_blend) * contrastive_similarity

        token_gate = torch.sigmoid(self.gate_scale * similarity + self.gate_bias)
        token_gate = token_gate.pow(self.gate_power)

        token_energy = self._compute_token_energy(z_s)
        if self.token_energy_suppress:
            token_gate = token_gate / token_energy.clamp(min=self.energy_min_denom)

        center_weight = self._build_grid_center_weight(
            num_tokens=Ns,
            device=search_tokens.device,
            dtype=search_tokens.dtype,
            bias_strength=self.center_bias,
        )
        token_gate = (token_gate * center_weight).clamp(0.0, 1.0)

        fusion = torch.cat([z_s, context, pos_proto_expand, bg_proto_expand], dim=-1)

        if self.use_gate:
            gate_channel = self.channel_gate(fusion)
        else:
            gate_channel = torch.ones_like(z_s)

        refine_feat = self.refine_mlp(fusion)
        refine_feat = (
            refine_feat
            + self.context_gain * context
            + self.bg_proto_weight * (pos_proto_expand - bg_proto_expand)
        )
        refine_feat = self.out_drop(refine_feat)

        total_gate = token_gate * gate_channel
        refined_search = search_tokens + self.gamma * total_gate * refine_feat

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "template_prototype": pos_proto,
                "background_prototype": bg_proto,
                "template_weights": template_weights,
                "raw_scores": raw_scores,
                "scores": scores,
                "attn": attn,
                "topk_indices": topk_indices,
                "context": context,
                "aggregated_similarity": aggregated_similarity,
                "pos_similarity": pos_similarity,
                "bg_similarity": bg_similarity,
                "contrastive_similarity": contrastive_similarity,
                "similarity": similarity,
                "gate": token_gate,
                "gate_channel": gate_channel,
                "refine_feat": refine_feat,
                "token_energy": token_energy,
                "center_weight": center_weight,
                "score_center_prior": score_center_prior,
                "gamma": self.gamma.detach(),
            }
            return refined_search, aux

        return refined_search


TGSN = TGSNV3


def build_tgsn_v3_from_config(cfg) -> TGSNV3:
    hidden_dim = getattr(cfg.model, "tgsn_hidden_dim", cfg.model.embed_dim)
    return TGSNV3(
        dim=cfg.model.embed_dim,
        hidden_dim=hidden_dim,
        topk=getattr(cfg.model, "tgsn_topk", 4),
        temperature=getattr(cfg.model, "tgsn_temp", 0.7),
        attn_sharpen=getattr(cfg.model, "tgsn_attn_sharpen", 0.4),
        act_layer=getattr(cfg.model, "act_layer", "gelu"),
        qkv_bias=True,
        proj_drop=getattr(cfg.model, "drop_rate", 0.0),
        use_gate=getattr(cfg.model, "tgsn_use_gate", True),
        gamma_init=getattr(cfg.model, "tgsn_gamma_init", 0.1),
        gate_scale=getattr(cfg.model, "tgsn_gate_scale", 5.0),
        gate_power=getattr(cfg.model, "tgsn_gate_power", 2.0),
        context_gain=getattr(cfg.model, "tgsn_context_gain", 0.25),
        token_energy_suppress=getattr(cfg.model, "tgsn_token_energy_suppress", True),
        energy_min_denom=getattr(cfg.model, "tgsn_energy_min_denom", 1.0),
        center_bias=getattr(cfg.model, "tgsn_center_bias", 3.0),
        score_center_bias=getattr(cfg.model, "tgsn_score_center_bias", 0.5),
        template_center_bias=getattr(cfg.model, "tgsn_template_center_bias", 1.0),
        score_scale_init=getattr(cfg.model, "tgsn_score_scale_init", 8.0),
        bg_proto_weight=getattr(cfg.model, "tgsn_bg_proto_weight", 0.35),
        sim_blend=getattr(cfg.model, "tgsn_sim_blend", 0.65),
        bg_blend=getattr(cfg.model, "tgsn_bg_blend", 0.35),
    )


def build_tgsn_from_config(cfg) -> TGSNV3:
    return build_tgsn_v3_from_config(cfg)