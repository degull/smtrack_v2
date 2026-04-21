from __future__ import annotations
import os
import sys
from typing import Dict, List, Optional

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from models.patch_embed import build_patch_embed_from_config
from models.tgsn_v3 import build_tgsn_from_config
from models.sasm_backbone import build_sasm_backbone_from_config
from models.air import build_air_from_config
from models.box_head import build_box_head_from_config
from models.recovery_head import build_recovery_head_from_config

# optional
try:
    from models.sa_assm import build_sa_assm_from_config
except Exception:
    build_sa_assm_from_config = None


class SMTrackSAIR(nn.Module):
    """
    SMTrack + SAIR main model

    Pipeline:
      template/search
        -> patch embed
        -> TGSN
        -> backbone
        -> SA-ASSM (optional)
        -> AIR (optional)
        -> box head
        -> recovery head

    Additional:
      backbone_scores: backbone output feature quality score for direct supervision

    Returns:
      {
        "pred_boxes": [B,4],
        "pred_scores": [B,1],
        "recovery_boxes": [B,4] or None,
        "recovery_scores": [B,1] or None,
        "backbone_scores": [B,1],
        "h_next_list": List[[B,N,H]],
        ...
      }
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg

        self.use_tgsn = bool(getattr(cfg.model, "use_tgsn", True))
        self.use_sa_assm = bool(getattr(cfg.model, "use_sa_assm", False))
        self.use_air = bool(getattr(cfg.model, "use_air", True))
        self.use_recovery_head = bool(getattr(cfg.model, "use_recovery_head", True))

        self.patch_embed = build_patch_embed_from_config(cfg)

        self.tgsn = build_tgsn_from_config(cfg) if self.use_tgsn else None
        self.backbone = build_sasm_backbone_from_config(cfg)

        if self.use_sa_assm:
            if build_sa_assm_from_config is None:
                raise ImportError("use_sa_assm=True but build_sa_assm_from_config could not be imported.")
            self.sa_assm = build_sa_assm_from_config(cfg)
        else:
            self.sa_assm = None

        self.air = build_air_from_config(cfg) if self.use_air else None
        self.box_head = build_box_head_from_config(cfg)
        self.recovery_head = build_recovery_head_from_config(cfg) if self.use_recovery_head else None

        dim = int(cfg.model.embed_dim)
        hidden_dim = max(dim // 2, 64)

        # backbone direct supervision head
        self.backbone_score_norm = nn.LayerNorm(dim)
        self.backbone_score_head = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, 1, bias=True),
        )

    def _prepare_template_for_patch_embed(self, template: torch.Tensor) -> torch.Tensor:
        if template.dim() == 4:
            return template

        if template.dim() == 5:
            fusion = getattr(self.cfg.model, "template_fusion", "mean").lower()
            if fusion == "first":
                return template[:, 0]
            return template.mean(dim=1)

        raise ValueError(
            f"template must be [B,C,H,W] or [B,T,C,H,W], got {list(template.shape)}"
        )

    def _build_tgsn_prior(self, tgsn_aux: Optional[Dict[str, torch.Tensor]]) -> Optional[torch.Tensor]:
        if tgsn_aux is None:
            return None
        if "similarity" not in tgsn_aux:
            return None
        return torch.sigmoid(tgsn_aux["similarity"])

    def _pool_backbone_feature(
        self,
        backbone_out: torch.Tensor,
        tgsn_prior: Optional[torch.Tensor],
        backbone_aux: Optional[Dict[str, torch.Tensor]],
    ):
        """
        Build pooled backbone feature for direct supervision.

        Priority:
          1) backbone final_target_prior if available
          2) tgsn_prior
          3) simple mean pooling
        """
        x = self.backbone_score_norm(backbone_out)

        pooled_mode = "mean"
        pooled_weight = None

        if isinstance(backbone_aux, dict) and backbone_aux.get("final_target_prior", None) is not None:
            pooled_weight = backbone_aux["final_target_prior"]
            pooled_mode = "backbone_final_target_prior"
        elif tgsn_prior is not None:
            pooled_weight = tgsn_prior
            pooled_mode = "tgsn_prior"

        if pooled_weight is not None:
            pooled_weight = pooled_weight.clamp(0.0, 1.0)
            pooled_feat = (x * pooled_weight).sum(dim=1) / (pooled_weight.sum(dim=1) + 1e-6)
        else:
            pooled_feat = x.mean(dim=1)

        return pooled_feat, pooled_mode, pooled_weight

    def _compute_backbone_scores(
        self,
        backbone_out: torch.Tensor,
        tgsn_prior: Optional[torch.Tensor],
        backbone_aux: Optional[Dict[str, torch.Tensor]],
    ):
        pooled_feat, pooled_mode, pooled_weight = self._pool_backbone_feature(
            backbone_out=backbone_out,
            tgsn_prior=tgsn_prior,
            backbone_aux=backbone_aux,
        )
        backbone_scores = self.backbone_score_head(pooled_feat)

        backbone_score_aux = {
            "pooled_feat": pooled_feat,
            "pooled_mode": pooled_mode,
            "pooled_weight": pooled_weight,
        }
        return backbone_scores, backbone_score_aux

    def forward(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
        h_prev_list: Optional[List[torch.Tensor]] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if search.dim() != 4:
            raise ValueError(f"search must be [B,C,H,W], got {list(search.shape)}")

        template_for_patch = self._prepare_template_for_patch_embed(template)

        # 1) patch embed
        z_tokens, x_tokens, z_grid, x_grid = self.patch_embed(template_for_patch, search)

        # 2) TGSN
        if self.use_tgsn and self.tgsn is not None:
            search_tokens_refined, tgsn_aux = self.tgsn(
                z_tokens,
                x_tokens,
                return_aux=True,
            )
        else:
            search_tokens_refined = x_tokens
            tgsn_aux = {}

        tgsn_prior = self._build_tgsn_prior(tgsn_aux)

        # 3) backbone
        backbone_out, h_next_list, backbone_aux = self.backbone(
            search_tokens_refined,
            h_prev_list=h_prev_list,
            tgsn_prior=tgsn_prior,
            return_aux=True,
        )

        # 3.5) backbone direct score for supervision
        backbone_scores, backbone_score_aux = self._compute_backbone_scores(
            backbone_out=backbone_out,
            tgsn_prior=tgsn_prior,
            backbone_aux=backbone_aux,
        )

        # 4) SA-ASSM
        if self.use_sa_assm and self.sa_assm is not None:
            sa_assm_out, sa_assm_aux = self.sa_assm(backbone_out, return_aux=True)
            air_input = sa_assm_out
        else:
            sa_assm_out, sa_assm_aux = None, None
            air_input = backbone_out

        # 5) AIR
        if self.use_air and self.air is not None:
            refine_feat = tgsn_aux["refine_feat"] if isinstance(tgsn_aux, dict) and "refine_feat" in tgsn_aux else air_input
            air_out, air_aux = self.air(
                air_input,
                refine_feat,
                target_prior=tgsn_prior,
                return_aux=True,
            )
        else:
            air_out, air_aux = air_input, None

        # 6) Main head
        pred_boxes, pred_scores, box_aux = self.box_head(
            air_out,
            return_aux=True,
        )

        # 7) Recovery head
        if self.recovery_head is not None:
            recovery_boxes, recovery_scores = self.recovery_head(air_out)
        else:
            recovery_boxes, recovery_scores = None, None

        outputs: Dict[str, torch.Tensor] = {
            "pred_boxes": pred_boxes,
            "pred_scores": pred_scores,
            "recovery_boxes": recovery_boxes,
            "recovery_scores": recovery_scores,
            "backbone_scores": backbone_scores,
            "h_next_list": h_next_list,
            "template_tokens": z_tokens,
            "search_tokens": x_tokens,
            "tgsn_out": search_tokens_refined,
            "backbone_out": backbone_out,
            "air_out": air_out,
        }

        if sa_assm_out is not None:
            outputs["sa_assm_out"] = sa_assm_out

        if return_aux:
            outputs["template_grid"] = z_grid
            outputs["search_grid"] = x_grid
            outputs["tgsn_aux"] = tgsn_aux
            outputs["backbone_aux"] = backbone_aux
            outputs["backbone_score_aux"] = backbone_score_aux
            outputs["sa_assm_aux"] = sa_assm_aux
            outputs["air_aux"] = air_aux
            outputs["box_aux"] = box_aux
            outputs["tgsn_prior"] = tgsn_prior

        return outputs


def build_smtrack_sair_from_config(cfg) -> SMTrackSAIR:
    return SMTrackSAIR(cfg)