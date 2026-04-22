# models/smtrack_sair.py

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from models.patch_embed import build_patch_embed_from_config
from models.tgsn import build_tgsn_from_config
from models.sasm_backbone import build_sasm_backbone_from_config
from models.sa_assm import build_sa_assm_from_config
from models.air import build_air_from_config
from models.box_head import build_box_head_from_config


class SMTrackSAIR(nn.Module):
    """
    Full model wrapper:
        template/search -> patch embed -> TGSN -> SASM backbone -> SA-ASSM -> AIR -> box head

    TGSN verification-aware version:
      - passes template/search bbox into TGSN when available
      - exposes TGSN aux in final output
      - keeps ablation switches for TGSN / SA-ASSM / AIR
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg

        self.use_tgsn = bool(getattr(cfg.model, "use_tgsn", True))
        self.use_sa_assm = bool(getattr(cfg.model, "use_sa_assm", True))
        self.use_air = bool(getattr(cfg.model, "use_air", True))

        self.patch_embed = build_patch_embed_from_config(cfg)
        self.tgsn = build_tgsn_from_config(cfg)
        self.backbone = build_sasm_backbone_from_config(cfg)
        self.sa_assm = build_sa_assm_from_config(cfg)
        self.air = build_air_from_config(cfg)
        self.box_head = build_box_head_from_config(cfg)

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------
    @staticmethod
    def _select_last_template_frame(template: torch.Tensor) -> torch.Tensor:
        """
        template:
          - [B, C, H, W]
          - [B, T, C, H, W]
        return:
          - [B, C, H, W]
        """
        if template.dim() == 4:
            return template
        if template.dim() == 5:
            return template[:, -1]
        raise ValueError(f"template must be 4D or 5D, got {list(template.shape)}")

    @staticmethod
    def _select_last_template_box(
        template_bbox: Optional[torch.Tensor],
        template_bbox_seq: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """
        template_bbox:
          - [B,4]
        template_bbox_seq:
          - [B,T,4]
          - [B,4,4] if num_templates=4
        return:
          - [B,4] or None
        """
        if template_bbox_seq is not None:
            if template_bbox_seq.dim() == 3 and template_bbox_seq.size(-1) == 4:
                return template_bbox_seq[:, -1]
            if template_bbox_seq.dim() == 2 and template_bbox_seq.size(-1) == 4:
                return template_bbox_seq
            raise ValueError(
                f"template_bbox_seq must be [B,T,4] or [B,4], got {list(template_bbox_seq.shape)}"
            )

        if template_bbox is None:
            return None

        if template_bbox.dim() == 2 and template_bbox.size(-1) == 4:
            return template_bbox

        raise ValueError(f"template_bbox must be [B,4], got {list(template_bbox.shape)}")

    @staticmethod
    def _validate_search(search: torch.Tensor) -> None:
        if search.dim() != 4:
            raise ValueError(f"search must be [B,C,H,W], got {list(search.shape)}")

    # --------------------------------------------------
    # Forward
    # --------------------------------------------------
    def forward(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
        template_bbox: Optional[torch.Tensor] = None,       # [B,4]
        search_bbox: Optional[torch.Tensor] = None,         # [B,4]
        template_bbox_seq: Optional[torch.Tensor] = None,   # [B,T,4]
        h_prev_list: Optional[List[torch.Tensor]] = None,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        """
        Inputs
        ------
        template:
            [B, C, Ht, Wt] or [B, Tt, C, Ht, Wt]
        search:
            [B, C, Hs, Ws]
        template_bbox:
            [B,4] normalized cxcywh for pair template crop
        search_bbox:
            [B,4] normalized cxcywh for current search crop
        template_bbox_seq:
            [B,Tt,4] normalized boxes aligned with template memory if available
        h_prev_list:
            list of previous backbone hidden states
        return_aux:
            whether to include all intermediate outputs

        Returns
        -------
        dict containing at minimum:
            pred_boxes, pred_scores, h_next_list
        and when available:
            TGSN / backbone / box_head aux
        """
        self._validate_search(search)

        template_last = self._select_last_template_frame(template)
        template_bbox_last = self._select_last_template_box(
            template_bbox=template_bbox,
            template_bbox_seq=template_bbox_seq,
        )

        # --------------------------------------------------
        # Patch embedding
        # --------------------------------------------------
        template_tokens, search_tokens, template_grid, search_grid = self.patch_embed(
            template_last,
            search,
        )

        # --------------------------------------------------
        # TGSN
        # --------------------------------------------------
        tgsn_aux: Dict[str, Any] | None = None
        if self.use_tgsn:
            search_tokens_refined, tgsn_aux = self.tgsn(
                template_tokens=template_tokens,
                search_tokens=search_tokens,
                template_bbox=template_bbox_last,
                search_bbox=search_bbox,
                template_grid_size=template_grid,
                search_grid_size=search_grid,
                return_aux=True,
            )
        else:
            search_tokens_refined = search_tokens
            tgsn_aux = {
                "template_prototype": None,
                "template_token_mask": None,
                "search_token_mask": None,
                "similarity": None,
                "gate_logits": None,
                "gate": None,
                "phi_out": None,
                "gamma": None,
                "prototype_source": "disabled",
                "template_grid_size": template_grid,
                "search_grid_size": search_grid,
                "gate_target_mean": None,
                "gate_bg_mean": None,
                "gate_separation": None,
                "sim_target_mean": None,
                "sim_bg_mean": None,
                "sim_separation": None,
                "template_mask_ratio": None,
                "search_mask_ratio": None,
            }

        # --------------------------------------------------
        # Backbone
        # --------------------------------------------------
        backbone_out, h_next_list, backbone_aux = self.backbone(
            search_tokens_refined,
            h_prev_list=h_prev_list,
            return_aux=True,
        )

        # --------------------------------------------------
        # SA-ASSM
        # --------------------------------------------------
        if self.use_sa_assm:
            sa_assm_out, sa_assm_aux = self.sa_assm(
                backbone_out,
                return_aux=True,
            )
        else:
            sa_assm_out = backbone_out
            sa_assm_aux = {"disabled": True}

        # --------------------------------------------------
        # AIR
        # --------------------------------------------------
        if self.use_air:
            try:
                # AIR API v1: forward(x, return_aux=True)
                air_out, air_aux = self.air(
                    sa_assm_out,
                    return_aux=True,
                )
            except TypeError:
                # AIR API v2: forward(x, refine_feat, return_aux=True)
                # 현재 TGSN 검증 단계에서는 refine_feat로 backbone_out을 넣어 우선 연결만 맞춘다.
                air_out, air_aux = self.air(
                    sa_assm_out,
                    refine_feat=backbone_out,
                    return_aux=True,
                )
        else:
            air_out = sa_assm_out
            air_aux = {"disabled": True}

        # --------------------------------------------------
        # Box head
        # --------------------------------------------------
        pred_boxes, pred_scores, box_head_aux = self.box_head(
            air_out,
            return_aux=True,
        )

        out: Dict[str, Any] = {
            "pred_boxes": pred_boxes,               # [B,4]
            "pred_scores": pred_scores,             # [B,1]
            "h_next_list": h_next_list,             # list[[B,N,H]]
            "tgsn_aux": tgsn_aux,
            "template_grid": template_grid,
            "search_grid": search_grid,
        }

        if return_aux:
            out.update(
                {
                    "template_tokens": template_tokens,               # [B,Nt,C]
                    "search_tokens": search_tokens,                   # [B,Ns,C]
                    "search_tokens_refined": search_tokens_refined,   # [B,Ns,C]
                    "backbone_out": backbone_out,                     # [B,Ns,C]
                    "sa_assm_out": sa_assm_out,                       # [B,Ns,C]
                    "air_out": air_out,                               # [B,Ns,C]
                    "backbone_aux": backbone_aux,
                    "sa_assm_aux": sa_assm_aux,
                    "air_aux": air_aux,
                    "box_head_aux": box_head_aux,
                    "template_bbox_used": template_bbox_last,
                    "search_bbox_used": search_bbox,
                }
            )

        return out


def build_smtrack_sair_from_config(cfg) -> SMTrackSAIR:
    return SMTrackSAIR(cfg)


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    from configs.default import get_config
    from datasets.tracking_dataset import GOT10KTrackingDataset

    cfg = get_config()

    # 실제 GOT-10K 데이터셋 사용
    dataset = GOT10KTrackingDataset(
        cfg=cfg,
        split="train",
        transform=None,
        normalize=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    batch = next(iter(loader))

    model = build_smtrack_sair_from_config(cfg)
    model.eval()

    template = batch["template"]                      # [B,T,3,Ht,Wt] or [B,3,Ht,Wt]
    search = batch["search"]                          # [B,3,Hs,Ws]
    template_bbox = batch["template_bbox"]            # [B,4]
    search_bbox = batch["search_bbox"]                # [B,4]

    # template memory 전체 bbox가 있으면 같이 사용
    template_bbox_seq = None
    if "template_bbox_seq" in batch:
        tb = batch["template_bbox_seq"]
        if tb.dim() == 3:
            template_bbox_seq = tb                    # [B,T,4]
        elif tb.dim() == 2:
            template_bbox_seq = tb                    # [B,4]

    with torch.no_grad():
        out = model(
            template=template,
            search=search,
            template_bbox=template_bbox,
            search_bbox=search_bbox,
            template_bbox_seq=template_bbox_seq,
            h_prev_list=None,
            return_aux=True,
        )

    print("=== SMTrack SAIR Real GOT-10K Test ===")
    print("template input shape       :", tuple(template.shape))
    print("search input shape         :", tuple(search.shape))
    print("template_bbox shape        :", tuple(template_bbox.shape))
    print("search_bbox shape          :", tuple(search_bbox.shape))
    if template_bbox_seq is not None:
        print("template_bbox_seq shape    :", tuple(template_bbox_seq.shape))

    print("template_tokens shape      :", tuple(out["template_tokens"].shape))
    print("search_tokens shape        :", tuple(out["search_tokens"].shape))
    print("search_tokens_refined shape:", tuple(out["search_tokens_refined"].shape))
    print("backbone_out shape         :", tuple(out["backbone_out"].shape))
    print("sa_assm_out shape          :", tuple(out["sa_assm_out"].shape))
    print("air_out shape              :", tuple(out["air_out"].shape))
    print("pred_boxes shape           :", tuple(out["pred_boxes"].shape))
    print("pred_scores shape          :", tuple(out["pred_scores"].shape))
    print("template_grid              :", out["template_grid"])
    print("search_grid                :", out["search_grid"])
    print("num h_next_list            :", len(out["h_next_list"]))

    tgsn_aux = out.get("tgsn_aux", None)
    if tgsn_aux is not None:
        print("prototype source           :", tgsn_aux.get("prototype_source", None))

        if tgsn_aux.get("template_token_mask", None) is not None:
            print("template_token_mask shape  :", tuple(tgsn_aux["template_token_mask"].shape))
        if tgsn_aux.get("search_token_mask", None) is not None:
            print("search_token_mask shape    :", tuple(tgsn_aux["search_token_mask"].shape))
        if tgsn_aux.get("gate_logits", None) is not None:
            print("gate_logits shape          :", tuple(tgsn_aux["gate_logits"].shape))
        if tgsn_aux.get("gate", None) is not None:
            print("gate shape                 :", tuple(tgsn_aux["gate"].shape))
        if tgsn_aux.get("similarity", None) is not None:
            print("similarity shape           :", tuple(tgsn_aux["similarity"].shape))

        gate_target_mean = tgsn_aux.get("gate_target_mean", None)
        gate_bg_mean = tgsn_aux.get("gate_bg_mean", None)
        gate_separation = tgsn_aux.get("gate_separation", None)
        sim_target_mean = tgsn_aux.get("sim_target_mean", None)
        sim_bg_mean = tgsn_aux.get("sim_bg_mean", None)
        sim_separation = tgsn_aux.get("sim_separation", None)

        if gate_target_mean is not None:
            print("gate_target_mean           :", gate_target_mean)
        if gate_bg_mean is not None:
            print("gate_bg_mean               :", gate_bg_mean)
        if gate_separation is not None:
            print("gate_separation            :", gate_separation)
        if sim_target_mean is not None:
            print("sim_target_mean            :", sim_target_mean)
        if sim_bg_mean is not None:
            print("sim_bg_mean                :", sim_bg_mean)
        if sim_separation is not None:
            print("sim_separation             :", sim_separation)

    print("PASS: real GOT-10K sample forward through SMTrack SAIR completed")