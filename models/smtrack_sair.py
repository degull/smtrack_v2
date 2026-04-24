""" # models/smtrack_sair.py

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.patch_embed import build_patch_embed_from_config
from models.tgsn import build_tgsn_from_config
from models.sasm_backbone import build_sasm_backbone_from_config
from models.sa_assm import build_sa_assm_from_config
from models.air import build_air_from_config
from models.box_head import build_box_head_from_config


class SMTrackSAIR(nn.Module):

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
        # TGSN anchor + weak backbone controls
        # --------------------------------------------------
        self.use_tgsn_anchor = bool(getattr(cfg.model, "use_tgsn_anchor", True))

        # final mix:
        #   fused = bb_mix * backbone_out + tgsn_mix * tgsn_out + input_mix * raw_search
        self.tgsn_anchor_gain = float(getattr(cfg.model, "tgsn_anchor_gain", 0.70))
        self.backbone_mix_gain = float(getattr(cfg.model, "backbone_mix_gain", 0.30))
        self.input_residual_gain = float(getattr(cfg.model, "input_residual_gain", 0.10))

        # if True, use TGSN gate to preserve target tokens more strongly
        self.use_gate_guided_anchor = bool(getattr(cfg.model, "use_gate_guided_anchor", True))
        self.anchor_gate_strength = float(getattr(cfg.model, "anchor_gate_strength", 0.50))

        # safety clamp so one branch does not numerically explode relative to another
        self.use_norm_balancing = bool(getattr(cfg.model, "use_anchor_norm_balancing", True))
        self.anchor_eps = float(getattr(cfg.model, "anchor_eps", 1e-6))

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------
    @staticmethod
    def _select_last_template_frame(template: torch.Tensor) -> torch.Tensor:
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

    def _balance_like(self, src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if not self.use_norm_balancing:
            return src

        src_norm = src.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp_min(self.anchor_eps)
        ref_norm = ref.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp_min(self.anchor_eps)
        scale = (ref_norm / src_norm).detach()
        return src * scale

    def _apply_tgsn_anchor(
        self,
        raw_search_tokens: torch.Tensor,
        tgsn_out: torch.Tensor,
        backbone_out: torch.Tensor,
        tgsn_aux: Optional[Dict[str, Any]],
    ) -> tuple[torch.Tensor, Dict[str, Any]]:

        tgsn_bal = self._balance_like(tgsn_out, backbone_out)
        raw_bal = self._balance_like(raw_search_tokens, backbone_out)

        if self.use_gate_guided_anchor and tgsn_aux is not None and tgsn_aux.get("gate", None) is not None:
            gate = tgsn_aux["gate"]  # [B,N,1]
            if gate.dim() != 3 or gate.size(-1) != 1:
                raise ValueError(f"TGSN gate must be [B,N,1], got {list(gate.shape)}")

            # preserve TGSN more strongly on target-like tokens
            gate_anchor = 1.0 + self.anchor_gate_strength * gate
            tgsn_anchor_part = self.tgsn_anchor_gain * gate_anchor * tgsn_bal
        else:
            gate_anchor = None
            tgsn_anchor_part = self.tgsn_anchor_gain * tgsn_bal

        fused = (
            self.backbone_mix_gain * backbone_out
            + tgsn_anchor_part
            + self.input_residual_gain * raw_bal
        )

        anchor_aux = {
            "tgsn_balanced": tgsn_bal,
            "raw_balanced": raw_bal,
            "gate_anchor": gate_anchor,
            "tgsn_anchor_part": tgsn_anchor_part,
            "anchor_gain": self.tgsn_anchor_gain,
            "backbone_mix_gain": self.backbone_mix_gain,
            "input_residual_gain": self.input_residual_gain,
        }
        return fused, anchor_aux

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
        # TGSN anchor + weak backbone fusion
        # --------------------------------------------------
        if self.use_tgsn_anchor and self.use_tgsn:
            fused_backbone_out, anchor_aux = self._apply_tgsn_anchor(
                raw_search_tokens=search_tokens,
                tgsn_out=search_tokens_refined,
                backbone_out=backbone_out,
                tgsn_aux=tgsn_aux,
            )
        else:
            fused_backbone_out = backbone_out
            anchor_aux = {"disabled": True}

        # --------------------------------------------------
        # SA-ASSM
        # --------------------------------------------------
        if self.use_sa_assm:
            sa_assm_out, sa_assm_aux = self.sa_assm(
                fused_backbone_out,
                return_aux=True,
            )
        else:
            sa_assm_out = fused_backbone_out
            sa_assm_aux = {"disabled": True}

        # --------------------------------------------------
        # AIR
        # --------------------------------------------------
        if self.use_air:
            try:
                air_out, air_aux = self.air(
                    sa_assm_out,
                    return_aux=True,
                )
            except TypeError:
                air_out, air_aux = self.air(
                    sa_assm_out,
                    refine_feat=fused_backbone_out,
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
            "h_next_list": h_next_list,
            "tgsn_aux": tgsn_aux,
            "template_grid": template_grid,
            "search_grid": search_grid,
        }

        if return_aux:
            out.update(
                {
                    "template_tokens": template_tokens,
                    "search_tokens": search_tokens,
                    "search_tokens_refined": search_tokens_refined,
                    "backbone_out": backbone_out,
                    "fused_backbone_out": fused_backbone_out,
                    "sa_assm_out": sa_assm_out,
                    "air_out": air_out,
                    "backbone_aux": backbone_aux,
                    "anchor_aux": anchor_aux,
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

    template = batch["template"]
    search = batch["search"]
    template_bbox = batch["template_bbox"]
    search_bbox = batch["search_bbox"]

    template_bbox_seq = None
    if "template_bbox_seq" in batch:
        tb = batch["template_bbox_seq"]
        if tb.dim() == 3:
            template_bbox_seq = tb
        elif tb.dim() == 2:
            template_bbox_seq = tb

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
    print("template input shape        :", tuple(template.shape))
    print("search input shape          :", tuple(search.shape))
    print("template_bbox shape         :", tuple(template_bbox.shape))
    print("search_bbox shape           :", tuple(search_bbox.shape))
    if template_bbox_seq is not None:
        print("template_bbox_seq shape     :", tuple(template_bbox_seq.shape))

    print("template_tokens shape       :", tuple(out["template_tokens"].shape))
    print("search_tokens shape         :", tuple(out["search_tokens"].shape))
    print("search_tokens_refined shape :", tuple(out["search_tokens_refined"].shape))
    print("backbone_out shape          :", tuple(out["backbone_out"].shape))
    print("fused_backbone_out shape    :", tuple(out["fused_backbone_out"].shape))
    print("sa_assm_out shape           :", tuple(out["sa_assm_out"].shape))
    print("air_out shape               :", tuple(out["air_out"].shape))
    print("pred_boxes shape            :", tuple(out["pred_boxes"].shape))
    print("pred_scores shape           :", tuple(out["pred_scores"].shape))
    print("template_grid               :", out["template_grid"])
    print("search_grid                 :", out["search_grid"])
    print("num h_next_list             :", len(out["h_next_list"]))

    tgsn_aux = out.get("tgsn_aux", None)
    if tgsn_aux is not None:
        print("prototype source            :", tgsn_aux.get("prototype_source", None))
        if tgsn_aux.get("template_token_mask", None) is not None:
            print("template_token_mask shape   :", tuple(tgsn_aux["template_token_mask"].shape))
        if tgsn_aux.get("search_token_mask", None) is not None:
            print("search_token_mask shape     :", tuple(tgsn_aux["search_token_mask"].shape))
        if tgsn_aux.get("gate_logits", None) is not None:
            print("gate_logits shape           :", tuple(tgsn_aux["gate_logits"].shape))
        if tgsn_aux.get("gate", None) is not None:
            print("gate shape                  :", tuple(tgsn_aux["gate"].shape))
        if tgsn_aux.get("similarity", None) is not None:
            print("similarity shape            :", tuple(tgsn_aux["similarity"].shape))

        print("gate_target_mean            :", tgsn_aux.get("gate_target_mean", None))
        print("gate_bg_mean                :", tgsn_aux.get("gate_bg_mean", None))
        print("gate_separation             :", tgsn_aux.get("gate_separation", None))
        print("sim_target_mean             :", tgsn_aux.get("sim_target_mean", None))
        print("sim_bg_mean                 :", tgsn_aux.get("sim_bg_mean", None))
        print("sim_separation              :", tgsn_aux.get("sim_separation", None))

    anchor_aux = out.get("anchor_aux", None)
    if anchor_aux is not None:
        print("anchor disabled             :", anchor_aux.get("disabled", False))
        print("anchor_gain                 :", anchor_aux.get("anchor_gain", None))
        print("backbone_mix_gain           :", anchor_aux.get("backbone_mix_gain", None))
        print("input_residual_gain         :", anchor_aux.get("input_residual_gain", None))
        gate_anchor = anchor_aux.get("gate_anchor", None)
        if torch.is_tensor(gate_anchor):
            print("gate_anchor shape           :", tuple(gate_anchor.shape))

    print("PASS: real GOT-10K sample forward through SMTrack SAIR completed") """


# models/smtrack_sair.py

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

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

    TGSN-anchor + weak-backbone version:
      - preserves TGSN output with residual anchor
      - weakens backbone dominance by blending
      - can use TGSN gate as a target-aware preservation prior

    New:
      - if training phase is "tgsn_only", run only:
            patch_embed -> TGSN
        and return early without forwarding backbone / head.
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
        # TGSN anchor + weak backbone controls
        # --------------------------------------------------
        self.use_tgsn_anchor = bool(getattr(cfg.model, "use_tgsn_anchor", True))

        # final mix:
        #   fused = bb_mix * backbone_out + tgsn_mix * tgsn_out + input_mix * raw_search
        self.tgsn_anchor_gain = float(getattr(cfg.model, "tgsn_anchor_gain", 0.70))
        self.backbone_mix_gain = float(getattr(cfg.model, "backbone_mix_gain", 0.30))
        self.input_residual_gain = float(getattr(cfg.model, "input_residual_gain", 0.10))

        # if True, use TGSN gate to preserve target tokens more strongly
        self.use_gate_guided_anchor = bool(getattr(cfg.model, "use_gate_guided_anchor", True))
        self.anchor_gate_strength = float(getattr(cfg.model, "anchor_gate_strength", 0.50))

        # safety clamp so one branch does not numerically explode relative to another
        self.use_norm_balancing = bool(getattr(cfg.model, "use_anchor_norm_balancing", True))
        self.anchor_eps = float(getattr(cfg.model, "anchor_eps", 1e-6))

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------
    @staticmethod
    def _select_last_template_frame(template: torch.Tensor) -> torch.Tensor:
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

    def _balance_like(self, src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """
        Match src magnitude to ref magnitude roughly, to avoid one branch dominating.
        """
        if not self.use_norm_balancing:
            return src

        src_norm = src.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp_min(self.anchor_eps)
        ref_norm = ref.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp_min(self.anchor_eps)
        scale = (ref_norm / src_norm).detach()
        return src * scale

    def _apply_tgsn_anchor(
        self,
        raw_search_tokens: torch.Tensor,
        tgsn_out: torch.Tensor,
        backbone_out: torch.Tensor,
        tgsn_aux: Optional[Dict[str, Any]],
    ) -> tuple[torch.Tensor, Dict[str, Any]]:
        """
        Preserve TGSN information after backbone.

        Returns
        -------
        fused_tokens, anchor_aux
        """
        tgsn_bal = self._balance_like(tgsn_out, backbone_out)
        raw_bal = self._balance_like(raw_search_tokens, backbone_out)

        if self.use_gate_guided_anchor and tgsn_aux is not None and tgsn_aux.get("gate", None) is not None:
            gate = tgsn_aux["gate"]  # [B,N,1]
            if gate.dim() != 3 or gate.size(-1) != 1:
                raise ValueError(f"TGSN gate must be [B,N,1], got {list(gate.shape)}")

            # preserve TGSN more strongly on target-like tokens
            gate_anchor = 1.0 + self.anchor_gate_strength * gate
            tgsn_anchor_part = self.tgsn_anchor_gain * gate_anchor * tgsn_bal
        else:
            gate_anchor = None
            tgsn_anchor_part = self.tgsn_anchor_gain * tgsn_bal

        fused = (
            self.backbone_mix_gain * backbone_out
            + tgsn_anchor_part
            + self.input_residual_gain * raw_bal
        )

        anchor_aux = {
            "tgsn_balanced": tgsn_bal,
            "raw_balanced": raw_bal,
            "gate_anchor": gate_anchor,
            "tgsn_anchor_part": tgsn_anchor_part,
            "anchor_gain": self.tgsn_anchor_gain,
            "backbone_mix_gain": self.backbone_mix_gain,
            "input_residual_gain": self.input_residual_gain,
        }
        return fused, anchor_aux

    def _get_training_phase(self) -> str:
        """
        Read phase dynamically from cfg.
        train.py can set:
            cfg.train.current_phase = "tgsn_only" or "full_train"
        """
        train_cfg = getattr(self.cfg, "train", None)
        if train_cfg is None:
            return "full_train"
        return str(getattr(train_cfg, "current_phase", "full_train"))

    def _build_tgsn_only_passthrough_outputs(
        self,
        search_bbox: Optional[torch.Tensor],
        search_tokens: torch.Tensor,
        search_tokens_refined: torch.Tensor,
        tgsn_aux: Dict[str, Any],
        template_tokens: torch.Tensor,
        template_grid,
        search_grid,
    ) -> Dict[str, Any]:
        """
        In TGSN-only mode:
          - do NOT run backbone/head
          - return GT search box as passthrough pred_boxes if available
          - return zero logits pred_scores
        """
        B, Ns, C = search_tokens.shape
        device = search_tokens.device
        dtype = search_tokens.dtype

        if search_bbox is not None:
            pred_boxes = search_bbox.detach().clone()
        else:
            pred_boxes = torch.tensor(
                [[0.5, 0.5, 0.3, 0.3]],
                device=device,
                dtype=dtype,
            ).repeat(B, 1)

        pred_scores = torch.zeros(B, 1, device=device, dtype=dtype)
        h_next_list: List[torch.Tensor] = []

        out: Dict[str, Any] = {
            "pred_boxes": pred_boxes,
            "pred_scores": pred_scores,
            "h_next_list": h_next_list,
            "tgsn_aux": tgsn_aux,
            "template_grid": template_grid,
            "search_grid": search_grid,
            "template_tokens": template_tokens,
            "search_tokens": search_tokens,
            "search_tokens_refined": search_tokens_refined,
            "backbone_out": search_tokens_refined,
            "fused_backbone_out": search_tokens_refined,
            "sa_assm_out": search_tokens_refined,
            "air_out": search_tokens_refined,
            "backbone_aux": {"skipped_in_tgsn_only": True},
            "anchor_aux": {"skipped_in_tgsn_only": True},
            "sa_assm_aux": {"skipped_in_tgsn_only": True},
            "air_aux": {"skipped_in_tgsn_only": True},
            "box_head_aux": {"skipped_in_tgsn_only": True},
        }
        return out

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
        self._validate_search(search)

        phase = self._get_training_phase()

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
        # Early return in TGSN-only mode
        # --------------------------------------------------
        if phase == "tgsn_only":
            out = self._build_tgsn_only_passthrough_outputs(
                search_bbox=search_bbox,
                search_tokens=search_tokens,
                search_tokens_refined=search_tokens_refined,
                tgsn_aux=tgsn_aux,
                template_tokens=template_tokens,
                template_grid=template_grid,
                search_grid=search_grid,
            )
            if not return_aux:
                # keep same keys train.py expects
                return {
                    "pred_boxes": out["pred_boxes"],
                    "pred_scores": out["pred_scores"],
                    "h_next_list": out["h_next_list"],
                    "tgsn_aux": out["tgsn_aux"],
                    "template_grid": out["template_grid"],
                    "search_grid": out["search_grid"],
                }
            return out

        # --------------------------------------------------
        # Backbone
        # --------------------------------------------------
        backbone_out, h_next_list, backbone_aux = self.backbone(
            search_tokens_refined,
            h_prev_list=h_prev_list,
            return_aux=True,
        )

        # --------------------------------------------------
        # TGSN anchor + weak backbone fusion
        # --------------------------------------------------
        if self.use_tgsn_anchor and self.use_tgsn:
            fused_backbone_out, anchor_aux = self._apply_tgsn_anchor(
                raw_search_tokens=search_tokens,
                tgsn_out=search_tokens_refined,
                backbone_out=backbone_out,
                tgsn_aux=tgsn_aux,
            )
        else:
            fused_backbone_out = backbone_out
            anchor_aux = {"disabled": True}

        # --------------------------------------------------
        # SA-ASSM
        # --------------------------------------------------
        if self.use_sa_assm:
            sa_assm_out, sa_assm_aux = self.sa_assm(
                fused_backbone_out,
                return_aux=True,
            )
        else:
            sa_assm_out = fused_backbone_out
            sa_assm_aux = {"disabled": True}

        # --------------------------------------------------
        # AIR
        # --------------------------------------------------
        if self.use_air:
            try:
                air_out, air_aux = self.air(
                    sa_assm_out,
                    return_aux=True,
                )
            except TypeError:
                air_out, air_aux = self.air(
                    sa_assm_out,
                    refine_feat=fused_backbone_out,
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
            "h_next_list": h_next_list,
            "tgsn_aux": tgsn_aux,
            "template_grid": template_grid,
            "search_grid": search_grid,
        }

        if return_aux:
            out.update(
                {
                    "template_tokens": template_tokens,
                    "search_tokens": search_tokens,
                    "search_tokens_refined": search_tokens_refined,
                    "backbone_out": backbone_out,
                    "fused_backbone_out": fused_backbone_out,
                    "sa_assm_out": sa_assm_out,
                    "air_out": air_out,
                    "backbone_aux": backbone_aux,
                    "anchor_aux": anchor_aux,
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

    # example: force tgsn_only test
    cfg.train.current_phase = "tgsn_only"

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

    template = batch["template"]
    search = batch["search"]
    template_bbox = batch["template_bbox"]
    search_bbox = batch["search_bbox"]

    template_bbox_seq = None
    if "template_bbox_seq" in batch:
        tb = batch["template_bbox_seq"]
        if tb.dim() == 3:
            template_bbox_seq = tb
        elif tb.dim() == 2:
            template_bbox_seq = tb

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
    print("phase                       :", cfg.train.current_phase)
    print("template input shape        :", tuple(template.shape))
    print("search input shape          :", tuple(search.shape))
    print("template_bbox shape         :", tuple(template_bbox.shape))
    print("search_bbox shape           :", tuple(search_bbox.shape))
    if template_bbox_seq is not None:
        print("template_bbox_seq shape     :", tuple(template_bbox_seq.shape))

    print("template_tokens shape       :", tuple(out["template_tokens"].shape))
    print("search_tokens shape         :", tuple(out["search_tokens"].shape))
    print("search_tokens_refined shape :", tuple(out["search_tokens_refined"].shape))
    print("backbone_out shape          :", tuple(out["backbone_out"].shape))
    print("fused_backbone_out shape    :", tuple(out["fused_backbone_out"].shape))
    print("sa_assm_out shape           :", tuple(out["sa_assm_out"].shape))
    print("air_out shape               :", tuple(out["air_out"].shape))
    print("pred_boxes shape            :", tuple(out["pred_boxes"].shape))
    print("pred_scores shape           :", tuple(out["pred_scores"].shape))
    print("template_grid               :", out["template_grid"])
    print("search_grid                 :", out["search_grid"])
    print("num h_next_list             :", len(out["h_next_list"]))

    tgsn_aux = out.get("tgsn_aux", None)
    if tgsn_aux is not None:
        print("prototype source            :", tgsn_aux.get("prototype_source", None))
        if tgsn_aux.get("template_token_mask", None) is not None:
            print("template_token_mask shape   :", tuple(tgsn_aux["template_token_mask"].shape))
        if tgsn_aux.get("search_token_mask", None) is not None:
            print("search_token_mask shape     :", tuple(tgsn_aux["search_token_mask"].shape))
        if tgsn_aux.get("gate_logits", None) is not None:
            print("gate_logits shape           :", tuple(tgsn_aux["gate_logits"].shape))
        if tgsn_aux.get("gate", None) is not None:
            print("gate shape                  :", tuple(tgsn_aux["gate"].shape))
        if tgsn_aux.get("similarity", None) is not None:
            print("similarity shape            :", tuple(tgsn_aux["similarity"].shape))

        print("gate_target_mean            :", tgsn_aux.get("gate_target_mean", None))
        print("gate_bg_mean                :", tgsn_aux.get("gate_bg_mean", None))
        print("gate_separation             :", tgsn_aux.get("gate_separation", None))
        print("sim_target_mean             :", tgsn_aux.get("sim_target_mean", None))
        print("sim_bg_mean                 :", tgsn_aux.get("sim_bg_mean", None))
        print("sim_separation              :", tgsn_aux.get("sim_separation", None))

    print("PASS: SMTrack SAIR tgsn_only/full_train compatible forward completed")