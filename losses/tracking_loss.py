# losses/tracking_loss.py

from __future__ import annotations

import os
import sys
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.bbox_ops import (
    box_cxcywh_to_xyxy,
    matched_box_iou,
    matched_generalized_box_iou,
)


# =========================================================
# Basic utilities
# =========================================================

def _safe_mean(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros(())
    return x.mean()


def _reduce_loss_per_sample(
    loss_vec: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    loss_vec   : [B]
    valid_mask : [B] or [B,1] or None
    """
    if valid_mask is None:
        return loss_vec.mean()

    if valid_mask.dim() == 2 and valid_mask.size(-1) == 1:
        valid_mask = valid_mask.squeeze(-1)
    valid_mask = valid_mask.float()

    denom = valid_mask.sum().clamp_min(1.0)
    return (loss_vec * valid_mask).sum() / denom


def _prepare_target_scores(
    target_scores: torch.Tensor,
    pred_scores: torch.Tensor,
) -> torch.Tensor:
    """
    Ensure target_scores shape matches pred_scores.
    pred_scores   : [B,1]
    target_scores : [B], [B,1]
    """
    if target_scores.dim() == 1:
        target_scores = target_scores.unsqueeze(-1)
    if target_scores.shape != pred_scores.shape:
        raise ValueError(
            f"target_scores shape must match pred_scores. "
            f"Got target_scores={list(target_scores.shape)}, pred_scores={list(pred_scores.shape)}"
        )
    return target_scores.float()


def _prepare_valid_mask_from_target_boxes(target_boxes: torch.Tensor) -> torch.Tensor:
    """
    If target boxes are finite and size > 0, consider valid.
    target_boxes: [B,4] in normalized cxcywh
    returns: [B]
    """
    finite = torch.isfinite(target_boxes).all(dim=-1)
    size_ok = (target_boxes[:, 2] > 0) & (target_boxes[:, 3] > 0)
    return (finite & size_ok).float()


# =========================================================
# TGSN supervision helpers
# =========================================================

def compute_tgsn_gate_loss(
    tgsn_aux: Optional[Dict],
    search_token_mask: Optional[torch.Tensor] = None,
    pos_weight: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Supervise TGSN gate logits with GT-derived search token mask.

    tgsn_aux expected keys:
      - gate_logits: [B,N,1]
      - search_token_mask: [B,N] (optional if search_token_mask arg not passed)

    returns:
      loss_tgsn_gate, debug_dict
    """
    debug = {}

    if tgsn_aux is None:
        loss = torch.tensor(0.0)
        debug["loss_tgsn_gate"] = loss
        return loss, debug

    gate_logits = tgsn_aux.get("gate_logits", None)
    if gate_logits is None:
        loss = torch.tensor(0.0, device=next(iter([v for v in tgsn_aux.values() if torch.is_tensor(v)]), torch.tensor(0.0)).device)
        debug["loss_tgsn_gate"] = loss
        return loss, debug

    if search_token_mask is None:
        search_token_mask = tgsn_aux.get("search_token_mask", None)

    if search_token_mask is None:
        loss = gate_logits.new_zeros(())
        debug["loss_tgsn_gate"] = loss
        return loss, debug

    if gate_logits.dim() == 3 and gate_logits.size(-1) == 1:
        gate_logits_2d = gate_logits.squeeze(-1)   # [B,N]
    else:
        raise ValueError(f"gate_logits must be [B,N,1], got {list(gate_logits.shape)}")

    if search_token_mask.dim() != 2:
        raise ValueError(f"search_token_mask must be [B,N], got {list(search_token_mask.shape)}")

    if gate_logits_2d.shape != search_token_mask.shape:
        raise ValueError(
            f"TGSN gate/mask shape mismatch: gate_logits={list(gate_logits_2d.shape)}, "
            f"search_token_mask={list(search_token_mask.shape)}"
        )

    target = search_token_mask.float()

    bce_kwargs = {}
    if pos_weight is not None:
        bce_kwargs["pos_weight"] = gate_logits_2d.new_tensor(float(pos_weight))

    loss_tgsn_gate = F.binary_cross_entropy_with_logits(
        gate_logits_2d,
        target,
        **bce_kwargs,
    )

    with torch.no_grad():
        gate = torch.sigmoid(gate_logits_2d)
        target_mean = ((gate * target).sum(dim=1) / target.sum(dim=1).clamp_min(1.0)).mean()
        bg = 1.0 - target
        bg_mean = ((gate * bg).sum(dim=1) / bg.sum(dim=1).clamp_min(1.0)).mean()
        separation = target_mean - bg_mean
        mask_ratio = target.mean()

    debug["loss_tgsn_gate"] = loss_tgsn_gate.detach()
    debug["gate_target_mean"] = target_mean.detach()
    debug["gate_bg_mean"] = bg_mean.detach()
    debug["gate_separation"] = separation.detach()
    debug["search_mask_ratio"] = mask_ratio.detach()
    return loss_tgsn_gate, debug


# =========================================================
# Main tracking loss
# =========================================================

class TrackingLoss(nn.Module):
    """
    Standard tracking loss with optional TGSN gate supervision.

    Inputs
    ------
    pred_boxes      : [B,4] normalized cxcywh
    pred_scores     : [B,1] raw logits
    target_boxes    : [B,4] normalized cxcywh
    target_scores   : [B,1] or [B]
    tgsn_aux        : optional dict from model["tgsn_aux"]
    search_token_mask: optional [B,N], overrides tgsn_aux["search_token_mask"]

    Loss
    ----
    total =
        cls_weight  * BCE(pred_scores, target_scores)
      + l1_weight   * L1(pred_boxes, target_boxes)
      + giou_weight * (1 - GIoU)
      + tgsn_gate_weight * BCE(gate_logits, search_token_mask)  (optional)
    """

    def __init__(
        self,
        cls_weight: float = 1.0,
        l1_weight: float = 5.0,
        giou_weight: float = 2.0,
        tgsn_gate_weight: float = 0.0,
        cls_use_quality_target: bool = True,
        tgsn_pos_weight: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.cls_weight = float(cls_weight)
        self.l1_weight = float(l1_weight)
        self.giou_weight = float(giou_weight)
        self.tgsn_gate_weight = float(tgsn_gate_weight)
        self.cls_use_quality_target = bool(cls_use_quality_target)
        self.tgsn_pos_weight = tgsn_pos_weight

    def forward(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
        target_boxes: torch.Tensor,
        target_scores: torch.Tensor,
        tgsn_aux: Optional[Dict] = None,
        search_token_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        if pred_boxes.dim() != 2 or pred_boxes.size(-1) != 4:
            raise ValueError(f"pred_boxes must be [B,4], got {list(pred_boxes.shape)}")
        if target_boxes.dim() != 2 or target_boxes.size(-1) != 4:
            raise ValueError(f"target_boxes must be [B,4], got {list(target_boxes.shape)}")
        if pred_scores.dim() != 2 or pred_scores.size(-1) != 1:
            raise ValueError(f"pred_scores must be [B,1], got {list(pred_scores.shape)}")

        if pred_boxes.size(0) != target_boxes.size(0) or pred_boxes.size(0) != pred_scores.size(0):
            raise ValueError(
                f"Batch mismatch: pred_boxes={list(pred_boxes.shape)}, "
                f"target_boxes={list(target_boxes.shape)}, pred_scores={list(pred_scores.shape)}"
            )

        B = pred_boxes.size(0)

        target_scores = _prepare_target_scores(target_scores, pred_scores)

        if valid_mask is None:
            valid_mask = _prepare_valid_mask_from_target_boxes(target_boxes)  # [B]

        if valid_mask.dim() == 2 and valid_mask.size(-1) == 1:
            valid_mask = valid_mask.squeeze(-1)
        valid_mask = valid_mask.float()

        # --------------------------------------------------
        # Classification loss
        # --------------------------------------------------
        if self.cls_use_quality_target:
            cls_targets = target_scores
        else:
            cls_targets = (target_scores > 0.5).float()

        loss_cls_per_sample = F.binary_cross_entropy_with_logits(
            pred_scores,
            cls_targets,
            reduction="none",
        ).squeeze(-1)  # [B]
        loss_cls = _reduce_loss_per_sample(loss_cls_per_sample, valid_mask)

        # --------------------------------------------------
        # Box L1 loss
        # --------------------------------------------------
        loss_l1_per_coord = F.l1_loss(pred_boxes, target_boxes, reduction="none")  # [B,4]
        loss_l1_per_sample = loss_l1_per_coord.mean(dim=-1)  # [B]
        loss_l1 = _reduce_loss_per_sample(loss_l1_per_sample, valid_mask)

        # --------------------------------------------------
        # GIoU loss
        # --------------------------------------------------
        pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        target_xyxy = box_cxcywh_to_xyxy(target_boxes)

        giou = matched_generalized_box_iou(pred_xyxy, target_xyxy)  # [B]
        loss_giou_per_sample = 1.0 - giou
        loss_giou = _reduce_loss_per_sample(loss_giou_per_sample, valid_mask)

        # --------------------------------------------------
        # Optional TGSN gate supervision
        # --------------------------------------------------
        loss_tgsn_gate = pred_boxes.new_zeros(())
        tgsn_debug = {}

        if self.tgsn_gate_weight > 0.0:
            loss_tgsn_gate_raw, tgsn_debug = compute_tgsn_gate_loss(
                tgsn_aux=tgsn_aux,
                search_token_mask=search_token_mask,
                pos_weight=self.tgsn_pos_weight,
            )
            if loss_tgsn_gate_raw.device != pred_boxes.device:
                loss_tgsn_gate_raw = loss_tgsn_gate_raw.to(pred_boxes.device)
            loss_tgsn_gate = loss_tgsn_gate_raw

        # --------------------------------------------------
        # Total
        # --------------------------------------------------
        total_loss = (
            self.cls_weight * loss_cls
            + self.l1_weight * loss_l1
            + self.giou_weight * loss_giou
            + self.tgsn_gate_weight * loss_tgsn_gate
        )

        if not return_aux:
            return total_loss

        with torch.no_grad():
            iou = matched_box_iou(pred_xyxy, target_xyxy)  # [B]
            score_sigmoid = pred_scores.sigmoid().squeeze(-1)  # [B]

        loss_dict: Dict[str, torch.Tensor] = {
            "loss_total": total_loss.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_l1": loss_l1.detach(),
            "loss_giou": loss_giou.detach(),
            "loss_tgsn_gate": loss_tgsn_gate.detach(),
            "iou": iou.mean().detach(),
            "giou": giou.mean().detach(),
            "score": score_sigmoid.mean().detach(),
            "target_score": target_scores.mean().detach(),
            "valid_ratio": valid_mask.mean().detach(),
        }

        for k, v in tgsn_debug.items():
            if torch.is_tensor(v):
                loss_dict[k] = v.detach()
            else:
                loss_dict[k] = v

        return total_loss, loss_dict


# =========================================================
# Builder
# =========================================================

def build_tracking_loss_from_config(cfg) -> TrackingLoss:
    # Safe config reading
    cls_weight = float(getattr(cfg.loss, "cls_weight", 1.0))
    l1_weight = float(getattr(cfg.loss, "l1_weight", 5.0))
    giou_weight = float(getattr(cfg.loss, "giou_weight", 2.0))
    tgsn_gate_weight = float(getattr(cfg.loss, "tgsn_gate_weight", 0.0))
    cls_use_quality_target = bool(getattr(cfg.loss, "cls_use_quality_target", True))

    tgsn_pos_weight = getattr(cfg.loss, "tgsn_pos_weight", None)
    if tgsn_pos_weight is not None:
        tgsn_pos_weight = float(tgsn_pos_weight)

    return TrackingLoss(
        cls_weight=cls_weight,
        l1_weight=l1_weight,
        giou_weight=giou_weight,
        tgsn_gate_weight=tgsn_gate_weight,
        cls_use_quality_target=cls_use_quality_target,
        tgsn_pos_weight=tgsn_pos_weight,
    )


# =========================================================
# Standalone test
# =========================================================

if __name__ == "__main__":
    class DummyLossCfg:
        cls_weight = 1.0
        l1_weight = 5.0
        giou_weight = 2.0
        tgsn_gate_weight = 0.5
        cls_use_quality_target = True
        tgsn_pos_weight = None

    class DummyCfg:
        loss = DummyLossCfg()

    cfg = DummyCfg()
    criterion = build_tracking_loss_from_config(cfg)

    B = 2
    N = 256

    pred_boxes = torch.tensor(
        [
            [0.50, 0.50, 0.20, 0.20],
            [0.45, 0.48, 0.25, 0.18],
        ],
        dtype=torch.float32,
    )
    pred_scores = torch.tensor([[0.2], [0.7]], dtype=torch.float32)

    target_boxes = torch.tensor(
        [
            [0.52, 0.51, 0.22, 0.21],
            [0.44, 0.47, 0.24, 0.20],
        ],
        dtype=torch.float32,
    )
    target_scores = torch.tensor([[0.8], [0.9]], dtype=torch.float32)

    gate_logits = torch.randn(B, N, 1)
    search_token_mask = torch.zeros(B, N)
    search_token_mask[:, 100:130] = 1.0

    tgsn_aux = {
        "gate_logits": gate_logits,
        "search_token_mask": search_token_mask,
    }

    loss, loss_dict = criterion(
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        target_boxes=target_boxes,
        target_scores=target_scores,
        tgsn_aux=tgsn_aux,
        return_aux=True,
    )

    print("=== TrackingLoss Test ===")
    print("loss           :", float(loss.item()))
    for k, v in loss_dict.items():
        if torch.is_tensor(v):
            if v.numel() == 1:
                print(f"{k:16s}: {float(v.item()):.6f}")
            else:
                print(f"{k:16s}: tensor shape {tuple(v.shape)}")
        else:
            print(f"{k:16s}: {v}")