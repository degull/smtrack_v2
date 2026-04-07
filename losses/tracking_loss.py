# losses/tracking_loss.py

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.bbox_ops import (
    box_cxcywh_to_xyxy,
    matched_generalized_box_iou,
    matched_box_iou,
)


class TrackingLoss(nn.Module):
    """
    Tracking loss for SMTrack-SAIR.

    Inputs:
        pred_boxes   : [B, 4] normalized cxcywh
        pred_scores  : [B, 1] logits (quality/objectness logits)
        target_boxes : [B, 4] normalized cxcywh
        target_scores: [B, 1] or [B], optional

    Loss terms:
        - cls:      BCEWithLogits(pred_scores, target_scores)
        - score:    L1(sigmoid(pred_scores), target_scores)
        - l1:       L1(pred_boxes, target_boxes)
        - giou:     1 - matched GIoU

    Final:
        total =
            cls_w   * cls_loss +
            score_w * score_loss +
            l1_w    * l1_loss +
            giou_w  * giou_loss

    Notes:
        - target_scores should ideally be IoU-quality targets from train.py
        - if target_scores is None, default is all-ones
    """

    def __init__(
        self,
        cls_loss_weight: float = 1.0,
        score_loss_weight: float = 2.0,
        l1_loss_weight: float = 5.0,
        giou_loss_weight: float = 2.0,
        cls_pos_weight: Optional[float] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()

        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction}")

        self.cls_loss_weight = float(cls_loss_weight)
        self.score_loss_weight = float(score_loss_weight)
        self.l1_loss_weight = float(l1_loss_weight)
        self.giou_loss_weight = float(giou_loss_weight)
        self.reduction = reduction

        if cls_pos_weight is not None:
            pos_weight = torch.tensor([float(cls_pos_weight)], dtype=torch.float32)
            self.cls_loss_fn = nn.BCEWithLogitsLoss(
                pos_weight=pos_weight,
                reduction=reduction,
            )
        else:
            self.cls_loss_fn = nn.BCEWithLogitsLoss(reduction=reduction)

    def _prepare_target_scores(
        self,
        pred_scores: torch.Tensor,
        target_scores: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Return target_scores with shape [B,1].
        """
        B = pred_scores.shape[0]

        if target_scores is None:
            return torch.ones((B, 1), dtype=pred_scores.dtype, device=pred_scores.device)

        if not isinstance(target_scores, torch.Tensor):
            raise TypeError(f"target_scores must be torch.Tensor or None, got {type(target_scores)}")

        if target_scores.dim() == 1:
            target_scores = target_scores.unsqueeze(-1)

        if target_scores.shape != pred_scores.shape:
            raise ValueError(
                f"target_scores shape mismatch: expected {list(pred_scores.shape)}, got {list(target_scores.shape)}"
            )

        return target_scores.to(dtype=pred_scores.dtype, device=pred_scores.device).clamp(0.0, 1.0)

    def _compute_cls_loss(
        self,
        pred_scores: torch.Tensor,
        target_scores: torch.Tensor,
    ) -> torch.Tensor:
        return self.cls_loss_fn(pred_scores, target_scores)

    def _compute_score_reg_loss(
        self,
        pred_scores: torch.Tensor,
        target_scores: torch.Tensor,
    ) -> torch.Tensor:
        """
        Direct quality regression loss on sigmoid(pred_scores).
        """
        pred_quality = pred_scores.sigmoid()
        return F.l1_loss(pred_quality, target_scores, reduction=self.reduction)

    def _compute_l1_loss(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
    ) -> torch.Tensor:
        return F.l1_loss(pred_boxes, target_boxes, reduction=self.reduction)

    def _compute_giou_loss(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
    ) -> torch.Tensor:
        """
        pred_boxes / target_boxes are normalized cxcywh [B,4]
        """
        pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        target_xyxy = box_cxcywh_to_xyxy(target_boxes)

        giou = matched_generalized_box_iou(pred_xyxy, target_xyxy)  # [B]
        giou_loss = 1.0 - giou

        if self.reduction == "mean":
            giou_loss = giou_loss.mean()
        elif self.reduction == "sum":
            giou_loss = giou_loss.sum()
        elif self.reduction == "none":
            pass

        return giou_loss

    def _compute_box_iou(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
    ) -> torch.Tensor:
        pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        target_xyxy = box_cxcywh_to_xyxy(target_boxes)
        iou = matched_box_iou(pred_xyxy, target_xyxy)
        return iou

    def forward(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
        target_boxes: torch.Tensor,
        target_scores: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """
        Args:
            pred_boxes   : [B, 4]
            pred_scores  : [B, 1] logits
            target_boxes : [B, 4]
            target_scores: [B, 1] or [B], optional

        Returns:
            total_loss
            aux dict (optional)
        """
        if not isinstance(pred_boxes, torch.Tensor):
            raise TypeError(f"pred_boxes must be torch.Tensor, got {type(pred_boxes)}")
        if not isinstance(pred_scores, torch.Tensor):
            raise TypeError(f"pred_scores must be torch.Tensor, got {type(pred_scores)}")
        if not isinstance(target_boxes, torch.Tensor):
            raise TypeError(f"target_boxes must be torch.Tensor, got {type(target_boxes)}")

        if pred_boxes.dim() != 2 or pred_boxes.shape[-1] != 4:
            raise ValueError(f"pred_boxes must be [B,4], got {list(pred_boxes.shape)}")
        if pred_scores.dim() != 2 or pred_scores.shape[-1] != 1:
            raise ValueError(f"pred_scores must be [B,1], got {list(pred_scores.shape)}")
        if target_boxes.dim() != 2 or target_boxes.shape[-1] != 4:
            raise ValueError(f"target_boxes must be [B,4], got {list(target_boxes.shape)}")

        if pred_boxes.shape[0] != pred_scores.shape[0] or pred_boxes.shape[0] != target_boxes.shape[0]:
            raise ValueError(
                f"Batch mismatch: pred_boxes={list(pred_boxes.shape)}, "
                f"pred_scores={list(pred_scores.shape)}, "
                f"target_boxes={list(target_boxes.shape)}"
            )

        target_boxes = target_boxes.to(dtype=pred_boxes.dtype, device=pred_boxes.device)
        target_scores = self._prepare_target_scores(pred_scores, target_scores)

        cls_loss = self._compute_cls_loss(pred_scores, target_scores)
        score_loss = self._compute_score_reg_loss(pred_scores, target_scores)
        l1_loss = self._compute_l1_loss(pred_boxes, target_boxes)
        giou_loss = self._compute_giou_loss(pred_boxes, target_boxes)

        total_loss = (
            self.cls_loss_weight * cls_loss
            + self.score_loss_weight * score_loss
            + self.l1_loss_weight * l1_loss
            + self.giou_loss_weight * giou_loss
        )

        if return_aux:
            with torch.no_grad():
                pred_quality = pred_scores.sigmoid()
                box_iou = self._compute_box_iou(pred_boxes, target_boxes)
                aux: Dict[str, torch.Tensor] = {
                    "loss_total": total_loss.detach(),
                    "loss_cls": cls_loss.detach(),
                    "loss_score": score_loss.detach(),
                    "loss_l1": l1_loss.detach(),
                    "loss_giou": giou_loss.detach(),
                    "pred_quality_mean": pred_quality.mean().detach(),
                    "target_score_mean": target_scores.mean().detach(),
                    "box_iou_mean": box_iou.mean().detach(),
                }
            return total_loss, aux

        return total_loss


def build_tracking_loss_from_config(cfg) -> TrackingLoss:
    return TrackingLoss(
        cls_loss_weight=cfg.train.cls_loss_weight,
        score_loss_weight=getattr(cfg.train, "score_loss_weight", 2.0),
        l1_loss_weight=cfg.train.l1_loss_weight,
        giou_loss_weight=cfg.train.giou_loss_weight,
        cls_pos_weight=None,
        reduction="mean",
    )


if __name__ == "__main__":
    import os
    import sys

    ROOT = os.path.dirname(os.path.dirname(__file__))
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    from configs.default import get_config

    cfg = get_config()
    criterion = build_tracking_loss_from_config(cfg)

    B = 2

    pred_boxes = torch.rand(B, 4)
    pred_scores = torch.randn(B, 1)

    target_boxes = torch.rand(B, 4)
    target_scores = torch.rand(B, 1)

    total_loss, aux = criterion(
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        target_boxes=target_boxes,
        target_scores=target_scores,
        return_aux=True,
    )

    print("=== TrackingLoss Test ===")
    print("pred_boxes         :", pred_boxes.shape)
    print("pred_scores        :", pred_scores.shape)
    print("target_boxes       :", target_boxes.shape)
    print("target_scores      :", target_scores.shape)
    print("total_loss         :", float(total_loss.item()))
    print("loss_cls           :", float(aux["loss_cls"].item()))
    print("loss_score         :", float(aux["loss_score"].item()))
    print("loss_l1            :", float(aux["loss_l1"].item()))
    print("loss_giou          :", float(aux["loss_giou"].item()))
    print("pred_quality_mean  :", float(aux["pred_quality_mean"].item()))
    print("target_score_mean  :", float(aux["target_score_mean"].item()))
    print("box_iou_mean       :", float(aux["box_iou_mean"].item()))