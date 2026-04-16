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

    Main branch inputs:
        pred_boxes    : [B, 4] normalized cxcywh
        pred_scores   : [B, 1] logits
        target_boxes  : [B, 4] normalized cxcywh
        target_scores : [B, 1] or [B], optional

    Recovery branch inputs (optional):
        recovery_boxes   : [B, 4]
        recovery_scores  : [B, 1]
        recovery_targets : usually same GT target_boxes / target_scores

    Main loss terms:
        - cls
        - score
        - l1 / smooth_l1
        - giou

    Recovery loss terms:
        - recovery cls
        - recovery score
        - recovery l1 / smooth_l1
        - recovery giou

    Final:
        total =
            main losses
            + recovery weights * recovery losses
    """

    def __init__(
        self,
        cls_loss_weight: float = 1.0,
        score_loss_weight: float = 2.0,
        l1_loss_weight: float = 5.0,
        giou_loss_weight: float = 2.0,

        recovery_cls_loss_weight: float = 1.0,
        recovery_score_loss_weight: float = 1.0,
        recovery_l1_loss_weight: float = 5.0,
        recovery_giou_loss_weight: float = 2.0,

        cls_pos_weight: Optional[float] = None,
        reduction: str = "mean",
        use_score_reg_loss: bool = True,
        use_recovery_score_reg_loss: bool = True,
        box_loss_type: str = "l1",   # l1 | smooth_l1
        smooth_l1_beta: float = 0.05,
        clamp_boxes_to_unit: bool = True,
    ) -> None:
        super().__init__()

        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction}")
        if box_loss_type not in ("l1", "smooth_l1"):
            raise ValueError(f"Unsupported box_loss_type: {box_loss_type}")

        self.cls_loss_weight = float(cls_loss_weight)
        self.score_loss_weight = float(score_loss_weight)
        self.l1_loss_weight = float(l1_loss_weight)
        self.giou_loss_weight = float(giou_loss_weight)

        self.recovery_cls_loss_weight = float(recovery_cls_loss_weight)
        self.recovery_score_loss_weight = float(recovery_score_loss_weight)
        self.recovery_l1_loss_weight = float(recovery_l1_loss_weight)
        self.recovery_giou_loss_weight = float(recovery_giou_loss_weight)

        self.reduction = reduction
        self.use_score_reg_loss = bool(use_score_reg_loss)
        self.use_recovery_score_reg_loss = bool(use_recovery_score_reg_loss)
        self.box_loss_type = str(box_loss_type)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.clamp_boxes_to_unit = bool(clamp_boxes_to_unit)

        if cls_pos_weight is not None:
            pos_weight = torch.tensor([float(cls_pos_weight)], dtype=torch.float32)
            self.cls_loss_fn = nn.BCEWithLogitsLoss(
                pos_weight=pos_weight,
                reduction=reduction,
            )
        else:
            self.cls_loss_fn = nn.BCEWithLogitsLoss(reduction=reduction)

    # -----------------------------------------------------
    # helpers
    # -----------------------------------------------------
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

    def _prepare_boxes(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_boxes = pred_boxes.to(dtype=target_boxes.dtype, device=target_boxes.device)
        target_boxes = target_boxes.to(dtype=pred_boxes.dtype, device=pred_boxes.device)

        if self.clamp_boxes_to_unit:
            pred_boxes = pred_boxes.clamp(0.0, 1.0)
            target_boxes = target_boxes.clamp(0.0, 1.0)

        return pred_boxes, target_boxes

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
        pred_quality = pred_scores.sigmoid()
        return F.l1_loss(pred_quality, target_scores, reduction=self.reduction)

    def _compute_box_reg_loss(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
    ) -> torch.Tensor:
        if self.box_loss_type == "l1":
            return F.l1_loss(pred_boxes, target_boxes, reduction=self.reduction)

        return F.smooth_l1_loss(
            pred_boxes,
            target_boxes,
            reduction=self.reduction,
            beta=self.smooth_l1_beta,
        )

    def _compute_giou_loss(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
    ) -> torch.Tensor:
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

    def _validate_main_inputs(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
        target_boxes: torch.Tensor,
    ) -> None:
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

        if not torch.isfinite(pred_boxes).all():
            raise ValueError("pred_boxes contains non-finite values")
        if not torch.isfinite(pred_scores).all():
            raise ValueError("pred_scores contains non-finite values")
        if not torch.isfinite(target_boxes).all():
            raise ValueError("target_boxes contains non-finite values")

    def _compute_single_branch_loss(
        self,
        *,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
        target_boxes: torch.Tensor,
        target_scores: Optional[torch.Tensor],
        use_score_reg_loss: bool,
        cls_w: float,
        score_w: float,
        l1_w: float,
        giou_w: float,
        prefix: str,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        target_scores = self._prepare_target_scores(pred_scores, target_scores)
        pred_boxes, target_boxes = self._prepare_boxes(pred_boxes, target_boxes)

        cls_loss = self._compute_cls_loss(pred_scores, target_scores)

        if use_score_reg_loss:
            score_loss = self._compute_score_reg_loss(pred_scores, target_scores)
        else:
            score_loss = pred_scores.new_zeros(())

        box_reg_loss = self._compute_box_reg_loss(pred_boxes, target_boxes)
        giou_loss = self._compute_giou_loss(pred_boxes, target_boxes)

        total = (
            cls_w * cls_loss
            + score_w * score_loss
            + l1_w * box_reg_loss
            + giou_w * giou_loss
        )

        with torch.no_grad():
            pred_quality = pred_scores.sigmoid()
            box_iou = self._compute_box_iou(pred_boxes, target_boxes)

            aux = {
                f"{prefix}loss_total": total.detach(),
                f"{prefix}loss_cls": cls_loss.detach(),
                f"{prefix}loss_score": score_loss.detach(),
                f"{prefix}loss_l1": box_reg_loss.detach(),
                f"{prefix}loss_giou": giou_loss.detach(),
                f"{prefix}pred_quality_mean": pred_quality.mean().detach(),
                f"{prefix}target_score_mean": target_scores.mean().detach(),
                f"{prefix}box_iou_mean": box_iou.mean().detach(),
            }

        return total, aux

    # -----------------------------------------------------
    # forward
    # -----------------------------------------------------
    def forward(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
        target_boxes: torch.Tensor,
        target_scores: Optional[torch.Tensor] = None,

        recovery_boxes: Optional[torch.Tensor] = None,
        recovery_scores: Optional[torch.Tensor] = None,
        recovery_target_boxes: Optional[torch.Tensor] = None,
        recovery_target_scores: Optional[torch.Tensor] = None,

        return_aux: bool = False,
    ):
        """
        Args:
            pred_boxes            : [B, 4]
            pred_scores           : [B, 1] logits
            target_boxes          : [B, 4]
            target_scores         : [B, 1] or [B], optional

            recovery_boxes        : [B, 4], optional
            recovery_scores       : [B, 1], optional
            recovery_target_boxes : [B, 4], optional (default=target_boxes)
            recovery_target_scores: [B, 1] or [B], optional (default=target_scores)

        Returns:
            total_loss
            aux dict (optional)
        """
        self._validate_main_inputs(pred_boxes, pred_scores, target_boxes)

        main_total, main_aux = self._compute_single_branch_loss(
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            target_boxes=target_boxes,
            target_scores=target_scores,
            use_score_reg_loss=self.use_score_reg_loss,
            cls_w=self.cls_loss_weight,
            score_w=self.score_loss_weight,
            l1_w=self.l1_loss_weight,
            giou_w=self.giou_loss_weight,
            prefix="",
        )

        total_loss = main_total
        aux: Dict[str, torch.Tensor] = {}
        aux.update(main_aux)

        # -------------------------------------------------
        # Recovery branch loss
        # -------------------------------------------------
        has_recovery = (recovery_boxes is not None) and (recovery_scores is not None)

        if has_recovery:
            if recovery_target_boxes is None:
                recovery_target_boxes = target_boxes
            if recovery_target_scores is None:
                recovery_target_scores = target_scores

            if not isinstance(recovery_boxes, torch.Tensor):
                raise TypeError(f"recovery_boxes must be torch.Tensor, got {type(recovery_boxes)}")
            if not isinstance(recovery_scores, torch.Tensor):
                raise TypeError(f"recovery_scores must be torch.Tensor, got {type(recovery_scores)}")

            if recovery_boxes.dim() != 2 or recovery_boxes.shape[-1] != 4:
                raise ValueError(f"recovery_boxes must be [B,4], got {list(recovery_boxes.shape)}")
            if recovery_scores.dim() != 2 or recovery_scores.shape[-1] != 1:
                raise ValueError(f"recovery_scores must be [B,1], got {list(recovery_scores.shape)}")

            if recovery_boxes.shape[0] != target_boxes.shape[0]:
                raise ValueError(
                    f"Batch mismatch: recovery_boxes={list(recovery_boxes.shape)}, "
                    f"target_boxes={list(target_boxes.shape)}"
                )
            if recovery_scores.shape[0] != target_boxes.shape[0]:
                raise ValueError(
                    f"Batch mismatch: recovery_scores={list(recovery_scores.shape)}, "
                    f"target_boxes={list(target_boxes.shape)}"
                )

            if not torch.isfinite(recovery_boxes).all():
                raise ValueError("recovery_boxes contains non-finite values")
            if not torch.isfinite(recovery_scores).all():
                raise ValueError("recovery_scores contains non-finite values")

            recovery_total, recovery_aux = self._compute_single_branch_loss(
                pred_boxes=recovery_boxes,
                pred_scores=recovery_scores,
                target_boxes=recovery_target_boxes,
                target_scores=recovery_target_scores,
                use_score_reg_loss=self.use_recovery_score_reg_loss,
                cls_w=self.recovery_cls_loss_weight,
                score_w=self.recovery_score_loss_weight,
                l1_w=self.recovery_l1_loss_weight,
                giou_w=self.recovery_giou_loss_weight,
                prefix="recovery_",
            )

            total_loss = total_loss + recovery_total
            aux.update(recovery_aux)
        else:
            if return_aux:
                zero = total_loss.detach() * 0.0
                aux.update(
                    {
                        "recovery_loss_total": zero,
                        "recovery_loss_cls": zero,
                        "recovery_loss_score": zero,
                        "recovery_loss_l1": zero,
                        "recovery_loss_giou": zero,
                        "recovery_pred_quality_mean": zero,
                        "recovery_target_score_mean": zero,
                        "recovery_box_iou_mean": zero,
                    }
                )

        if return_aux:
            aux["loss_total"] = total_loss.detach()
            return total_loss, aux

        return total_loss


def build_tracking_loss_from_config(cfg) -> TrackingLoss:
    return TrackingLoss(
        cls_loss_weight=float(getattr(cfg.train, "cls_loss_weight", 1.0)),
        score_loss_weight=float(getattr(cfg.train, "score_loss_weight", 2.0)),
        l1_loss_weight=float(getattr(cfg.train, "l1_loss_weight", 5.0)),
        giou_loss_weight=float(getattr(cfg.train, "giou_loss_weight", 2.0)),

        recovery_cls_loss_weight=float(getattr(cfg.train, "recovery_cls_loss_weight", 1.0)),
        recovery_score_loss_weight=float(getattr(cfg.train, "recovery_score_loss_weight", 1.0)),
        recovery_l1_loss_weight=float(getattr(cfg.train, "recovery_l1_loss_weight", 5.0)),
        recovery_giou_loss_weight=float(getattr(cfg.train, "recovery_giou_loss_weight", 2.0)),

        cls_pos_weight=None,
        reduction="mean",
        use_score_reg_loss=bool(getattr(cfg.train, "use_score_reg_loss", True)),
        use_recovery_score_reg_loss=bool(getattr(cfg.train, "use_recovery_score_reg_loss", True)),
        box_loss_type=str(getattr(cfg.train, "box_loss_type", "l1")),
        smooth_l1_beta=float(getattr(cfg.train, "smooth_l1_beta", 0.05)),
        clamp_boxes_to_unit=bool(getattr(cfg.train, "clamp_boxes_to_unit", True)),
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

    recovery_boxes = torch.rand(B, 4)
    recovery_scores = torch.randn(B, 1)

    target_boxes = torch.rand(B, 4)
    target_scores = torch.rand(B, 1)

    total_loss, aux = criterion(
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        target_boxes=target_boxes,
        target_scores=target_scores,
        recovery_boxes=recovery_boxes,
        recovery_scores=recovery_scores,
        recovery_target_boxes=target_boxes,
        recovery_target_scores=target_scores,
        return_aux=True,
    )

    print("=== TrackingLoss Test ===")
    print("pred_boxes                  :", pred_boxes.shape)
    print("pred_scores                 :", pred_scores.shape)
    print("recovery_boxes              :", recovery_boxes.shape)
    print("recovery_scores             :", recovery_scores.shape)
    print("target_boxes                :", target_boxes.shape)
    print("target_scores               :", target_scores.shape)
    print("total_loss                  :", float(total_loss.item()))
    print("loss_cls                    :", float(aux["loss_cls"].item()))
    print("loss_score                  :", float(aux["loss_score"].item()))
    print("loss_l1                     :", float(aux["loss_l1"].item()))
    print("loss_giou                   :", float(aux["loss_giou"].item()))
    print("recovery_loss_cls           :", float(aux["recovery_loss_cls"].item()))
    print("recovery_loss_score         :", float(aux["recovery_loss_score"].item()))
    print("recovery_loss_l1            :", float(aux["recovery_loss_l1"].item()))
    print("recovery_loss_giou          :", float(aux["recovery_loss_giou"].item()))
    print("box_iou_mean                :", float(aux["box_iou_mean"].item()))
    print("recovery_box_iou_mean       :", float(aux["recovery_box_iou_mean"].item()))