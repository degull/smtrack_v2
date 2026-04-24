# losses/tracking_loss.py

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.bbox_ops import box_cxcywh_to_xyxy

# =========================================================
# Safe numeric helpers
# =========================================================

def _safe_nan_to_num(
    x: torch.Tensor,
    nan: float = 0.0,
    posinf: float = 1.0,
    neginf: float = 0.0,
) -> torch.Tensor:
    return torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)


def _sanitize_cxcywh_unit(
    boxes: torch.Tensor,
    min_size: float = 0.05,
    max_size: float = 1.0,
) -> torch.Tensor:
    """
    Expect normalized cxcywh in [0, 1].
    """
    boxes = _safe_nan_to_num(boxes.float(), nan=0.5, posinf=1.0, neginf=0.0)

    cxcy = boxes[:, 0:2].clamp(0.0, 1.0)
    wh = boxes[:, 2:4].clamp(min=min_size, max=max_size)
    return torch.cat([cxcy, wh], dim=-1)


def _sanitize_scores(
    scores: torch.Tensor,
    clamp_abs: float = 20.0,
) -> torch.Tensor:
    scores = _safe_nan_to_num(scores.float(), nan=0.0, posinf=clamp_abs, neginf=-clamp_abs)
    return scores.clamp(-clamp_abs, clamp_abs)


def _sanitize_targets(
    scores: torch.Tensor,
) -> torch.Tensor:
    scores = _safe_nan_to_num(scores.float(), nan=0.0, posinf=1.0, neginf=0.0)
    return scores.clamp(0.0, 1.0)


def _safe_box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    boxes = _sanitize_cxcywh_unit(boxes)
    xyxy = box_cxcywh_to_xyxy(boxes)
    return _safe_nan_to_num(xyxy.float(), nan=0.0, posinf=1.0, neginf=0.0)


# =========================================================
# IoU / GIoU
# =========================================================

def _box_area_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    wh = (boxes[:, 2:4] - boxes[:, 0:2]).clamp(min=0.0)
    return wh[:, 0] * wh[:, 1]


def _matched_iou_xyxy(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor) -> torch.Tensor:
    """
    Pairwise matched IoU between pred[i] and target[i].
    """
    pred_xyxy = _safe_nan_to_num(pred_xyxy.float(), nan=0.0, posinf=1.0, neginf=0.0)
    target_xyxy = _safe_nan_to_num(target_xyxy.float(), nan=0.0, posinf=1.0, neginf=0.0)

    x1 = torch.max(pred_xyxy[:, 0], target_xyxy[:, 0])
    y1 = torch.max(pred_xyxy[:, 1], target_xyxy[:, 1])
    x2 = torch.min(pred_xyxy[:, 2], target_xyxy[:, 2])
    y2 = torch.min(pred_xyxy[:, 3], target_xyxy[:, 3])

    inter_w = (x2 - x1).clamp(min=0.0)
    inter_h = (y2 - y1).clamp(min=0.0)
    inter = inter_w * inter_h

    area_p = _box_area_xyxy(pred_xyxy)
    area_t = _box_area_xyxy(target_xyxy)

    union = (area_p + area_t - inter).clamp(min=1e-6)
    iou = inter / union
    return _safe_nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)


def _matched_giou_xyxy(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor) -> torch.Tensor:
    pred_xyxy = _safe_nan_to_num(pred_xyxy.float(), nan=0.0, posinf=1.0, neginf=0.0)
    target_xyxy = _safe_nan_to_num(target_xyxy.float(), nan=0.0, posinf=1.0, neginf=0.0)

    x1 = torch.max(pred_xyxy[:, 0], target_xyxy[:, 0])
    y1 = torch.max(pred_xyxy[:, 1], target_xyxy[:, 1])
    x2 = torch.min(pred_xyxy[:, 2], target_xyxy[:, 2])
    y2 = torch.min(pred_xyxy[:, 3], target_xyxy[:, 3])

    inter_w = (x2 - x1).clamp(min=0.0)
    inter_h = (y2 - y1).clamp(min=0.0)
    inter = inter_w * inter_h

    area_p = _box_area_xyxy(pred_xyxy)
    area_t = _box_area_xyxy(target_xyxy)
    union = (area_p + area_t - inter).clamp(min=1e-6)
    iou = inter / union

    cx1 = torch.min(pred_xyxy[:, 0], target_xyxy[:, 0])
    cy1 = torch.min(pred_xyxy[:, 1], target_xyxy[:, 1])
    cx2 = torch.max(pred_xyxy[:, 2], target_xyxy[:, 2])
    cy2 = torch.max(pred_xyxy[:, 3], target_xyxy[:, 3])

    c_w = (cx2 - cx1).clamp(min=1e-6)
    c_h = (cy2 - cy1).clamp(min=1e-6)
    area_c = c_w * c_h

    giou = iou - (area_c - union) / area_c.clamp(min=1e-6)
    return _safe_nan_to_num(giou, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)


# =========================================================
# Config / main loss
# =========================================================

@dataclass
class TrackingLossConfig:
    cls_weight: float = 1.0
    l1_weight: float = 5.0
    giou_weight: float = 2.0

    tgsn_gate_weight: float = 0.0
    tgsn_pos_weight: float = 1.0

    # added: explicit separation supervision
    tgsn_gate_boost: float = 5.0
    tgsn_sep_weight: float = 2.0

    min_box_size: float = 0.05
    label_smoothing: float = 0.0


class TrackingLoss(nn.Module):
    def __init__(self, cfg: TrackingLossConfig):
        super().__init__()
        self.cfg = cfg

    def _safe_mean(self, values: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        values = _safe_nan_to_num(values.float(), nan=0.0, posinf=10.0, neginf=10.0)

        if valid_mask is None:
            return values.mean() if values.numel() > 0 else values.new_zeros(())

        valid_mask = valid_mask.float().view(-1)
        denom = valid_mask.sum().clamp_min(1.0)
        return (values.view(-1) * valid_mask).sum() / denom

    def _gate_loss(
        self,
        tgsn_aux: Optional[Dict[str, Any]],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        zero = torch.zeros((), device=self.device)

        out = {
            "loss_tgsn_gate": zero,
            "loss_tgsn_sep": zero,
            "gate_target_mean": zero,
            "gate_bg_mean": zero,
            "gate_separation": zero,
        }

        if tgsn_aux is None:
            return zero, zero, out

        gate_logits = tgsn_aux.get("gate_logits", None)
        gate = tgsn_aux.get("gate", None)
        search_token_mask = tgsn_aux.get("search_token_mask", None)

        if gate_logits is None or gate is None or search_token_mask is None:
            return zero, zero, out

        gate_logits = _safe_nan_to_num(gate_logits.float(), nan=0.0, posinf=20.0, neginf=-20.0)
        gate = _safe_nan_to_num(gate.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        target_mask = _safe_nan_to_num(search_token_mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

        if target_mask.ndim == 2:
            target_mask = target_mask.unsqueeze(-1)

        bg_mask = 1.0 - target_mask

        num_pos = target_mask.sum()
        num_neg = bg_mask.sum()

        gate_target_mean = (
            (gate * target_mask).sum() / num_pos.clamp_min(1.0)
            if num_pos.item() > 0
            else zero
        )
        gate_bg_mean = (
            (gate * bg_mask).sum() / num_neg.clamp_min(1.0)
            if num_neg.item() > 0
            else zero
        )
        gate_sep = gate_target_mean - gate_bg_mean

        out["gate_target_mean"] = gate_target_mean.detach()
        out["gate_bg_mean"] = gate_bg_mean.detach()
        out["gate_separation"] = gate_sep.detach()

        if self.cfg.tgsn_gate_weight <= 0.0:
            return zero, zero, out

        pos_weight = torch.tensor(
            [float(self.cfg.tgsn_pos_weight)],
            dtype=gate_logits.dtype,
            device=gate_logits.device,
        )

        if self.cfg.label_smoothing > 0.0:
            eps = float(self.cfg.label_smoothing)
            target_mask = target_mask * (1.0 - eps) + 0.5 * eps

        # BCE gate supervision
        loss_gate = F.binary_cross_entropy_with_logits(
            gate_logits,
            target_mask,
            pos_weight=pos_weight,
            reduction="mean",
        )
        loss_gate = _safe_nan_to_num(loss_gate, nan=0.0, posinf=10.0, neginf=10.0)

        # stronger gate supervision
        loss_gate = loss_gate * float(self.cfg.tgsn_gate_boost)

        # separation supervision:
        # minimize negative separation = maximize (target - bg)
        loss_sep = -gate_sep.mean()
        loss_sep = _safe_nan_to_num(loss_sep, nan=0.0, posinf=10.0, neginf=10.0)

        out["loss_tgsn_gate"] = loss_gate.detach()
        out["loss_tgsn_sep"] = loss_sep.detach()
        return loss_gate, loss_sep, out

    @property
    def device(self) -> torch.device:
        return next(self.parameters(), torch.empty(0)).device if len(list(self.parameters())) > 0 else torch.device("cpu")

    def forward(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
        target_boxes: torch.Tensor,
        target_scores: torch.Tensor,
        tgsn_aux: Optional[Dict[str, Any]] = None,
        valid_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        # -------------------------------------------------
        # Force float32-safe box/scores here
        # -------------------------------------------------
        pred_boxes = _sanitize_cxcywh_unit(pred_boxes, min_size=self.cfg.min_box_size)
        pred_scores = _sanitize_scores(pred_scores)
        target_boxes = _sanitize_cxcywh_unit(target_boxes, min_size=self.cfg.min_box_size)
        target_scores = _sanitize_targets(target_scores)

        if pred_scores.ndim == 1:
            pred_scores = pred_scores.unsqueeze(-1)
        if target_scores.ndim == 1:
            target_scores = target_scores.unsqueeze(-1)

        pred_xyxy = _safe_box_cxcywh_to_xyxy(pred_boxes)
        target_xyxy = _safe_box_cxcywh_to_xyxy(target_boxes)

        # -------------------------------------------------
        # Main losses
        # -------------------------------------------------
        loss_cls_raw = F.binary_cross_entropy_with_logits(
            pred_scores,
            target_scores,
            reduction="none",
        ).mean(dim=-1)
        loss_cls = self._safe_mean(loss_cls_raw, valid_mask)

        loss_l1_raw = F.l1_loss(pred_boxes, target_boxes, reduction="none").mean(dim=-1)
        loss_l1 = self._safe_mean(loss_l1_raw, valid_mask)

        giou = _matched_giou_xyxy(pred_xyxy, target_xyxy)
        loss_giou_raw = 1.0 - giou
        loss_giou = self._safe_mean(loss_giou_raw, valid_mask)

        iou = _matched_iou_xyxy(pred_xyxy, target_xyxy)

        # -------------------------------------------------
        # Optional TGSN gate supervision
        # -------------------------------------------------
        loss_gate, loss_sep, gate_dict = self._gate_loss(tgsn_aux)

        total = (
            self.cfg.cls_weight * loss_cls
            + self.cfg.l1_weight * loss_l1
            + self.cfg.giou_weight * loss_giou
            + self.cfg.tgsn_gate_weight * loss_gate
            + self.cfg.tgsn_sep_weight * loss_sep
        )
        total = _safe_nan_to_num(total, nan=0.0, posinf=10.0, neginf=10.0)

        aux = {
            "loss_total": total.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_l1": loss_l1.detach(),
            "loss_giou": loss_giou.detach(),
            "iou_mean": iou.detach().mean(),
            "giou_mean": giou.detach().mean(),
            **gate_dict,
        }

        if tgsn_aux is not None:
            for k in [
                "sim_target_mean",
                "sim_bg_mean",
                "sim_separation",
                "gate_target_mean",
                "gate_bg_mean",
                "gate_separation",
            ]:
                if k in tgsn_aux and torch.is_tensor(tgsn_aux[k]):
                    aux[k] = _safe_nan_to_num(
                        tgsn_aux[k].float().mean(),
                        nan=0.0,
                        posinf=10.0,
                        neginf=-10.0,
                    ).detach()

        if return_aux:
            return total, aux
        return total


# =========================================================
# Builder
# =========================================================

def build_tracking_loss_from_config(cfg) -> TrackingLoss:
    loss_cfg = getattr(cfg, "loss", None)

    obj = TrackingLossConfig(
        cls_weight=float(getattr(loss_cfg, "cls_weight", 1.0)),
        l1_weight=float(getattr(loss_cfg, "l1_weight", 5.0)),
        giou_weight=float(getattr(loss_cfg, "giou_weight", 2.0)),
        tgsn_gate_weight=float(getattr(loss_cfg, "tgsn_gate_weight", 0.0)),
        tgsn_pos_weight=float(getattr(loss_cfg, "tgsn_pos_weight", 1.0)),
        tgsn_gate_boost=float(getattr(loss_cfg, "tgsn_gate_boost", 5.0)),
        tgsn_sep_weight=float(getattr(loss_cfg, "tgsn_sep_weight", 2.0)),
        min_box_size=float(getattr(loss_cfg, "min_box_size", 0.05)),
        label_smoothing=float(getattr(loss_cfg, "label_smoothing", 0.0)),
    )
    return TrackingLoss(obj)


# =========================================================
# Standalone quick test
# =========================================================

if __name__ == "__main__":
    class DummyLossCfg:
        cls_weight = 1.0
        l1_weight = 5.0
        giou_weight = 2.0
        tgsn_gate_weight = 0.3
        tgsn_pos_weight = 2.0
        tgsn_gate_boost = 5.0
        tgsn_sep_weight = 2.0
        min_box_size = 0.05
        label_smoothing = 0.0

    class DummyCfg:
        loss = DummyLossCfg()

    cfg = DummyCfg()
    criterion = build_tracking_loss_from_config(cfg)

    B = 4
    pred_boxes = torch.tensor(
        [
            [0.5, 0.5, 0.2, 0.2],
            [0.4, 0.6, 0.3, 0.25],
            [float("nan"), 0.5, 0.0, 0.0],
            [0.6, 0.4, 0.1, 0.15],
        ],
        dtype=torch.float32,
    )
    pred_scores = torch.randn(B, 1)
    target_boxes = torch.tensor(
        [
            [0.5, 0.5, 0.2, 0.2],
            [0.42, 0.58, 0.28, 0.24],
            [0.5, 0.5, 0.2, 0.2],
            [0.58, 0.42, 0.12, 0.16],
        ],
        dtype=torch.float32,
    )
    target_scores = torch.tensor([[1.0], [0.8], [0.5], [1.0]], dtype=torch.float32)

    tgsn_aux = {
        "gate_logits": torch.randn(B, 256, 1),
        "gate": torch.sigmoid(torch.randn(B, 256, 1)),
        "search_token_mask": (torch.rand(B, 256) > 0.85).float(),
    }

    loss, aux = criterion(
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        target_boxes=target_boxes,
        target_scores=target_scores,
        tgsn_aux=tgsn_aux,
        return_aux=True,
    )

    print("loss:", float(loss.item()))
    for k, v in aux.items():
        if torch.is_tensor(v):
            print(k, float(v.mean().item()))
        else:
            print(k, v)