""" # utils/bbox_ops.py

from __future__ import annotations

from typing import Tuple

import torch


# =========================================================
# Basic box format conversion
# =========================================================

def box_xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    x, y, w, h = boxes.unbind(dim=-1)
    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:

    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    w = x2 - x1
    h = y2 - y1
    return torch.stack([x1, y1, w, h], dim=-1)


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(dim=-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:

    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    w = x2 - x1
    h = y2 - y1
    return torch.stack([cx, cy, w, h], dim=-1)


# =========================================================
# Normalize / Denormalize
# =========================================================

def normalize_boxes_xyxy(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes / scale


def denormalize_boxes_xyxy(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes * scale


def normalize_boxes_cxcywh(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes / scale


def denormalize_boxes_cxcywh(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes * scale


# =========================================================
# Clamp / validity
# =========================================================

def clamp_boxes_xyxy(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    h, w = image_size
    x1 = boxes[..., 0].clamp(min=0, max=w - 1)
    y1 = boxes[..., 1].clamp(min=0, max=h - 1)
    x2 = boxes[..., 2].clamp(min=0, max=w - 1)
    y2 = boxes[..., 3].clamp(min=0, max=h - 1)
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    w = (boxes[..., 2] - boxes[..., 0]).clamp(min=0)
    h = (boxes[..., 3] - boxes[..., 1]).clamp(min=0)
    return w * h


def is_valid_box_xyxy(boxes: torch.Tensor, min_size: float = 1.0) -> torch.Tensor:
    w = boxes[..., 2] - boxes[..., 0]
    h = boxes[..., 3] - boxes[..., 1]
    finite = torch.isfinite(boxes).all(dim=-1)
    return finite & (w >= min_size) & (h >= min_size)


def is_valid_box_cxcywh(boxes: torch.Tensor, min_size: float = 1.0) -> torch.Tensor:
    w = boxes[..., 2]
    h = boxes[..., 3]
    finite = torch.isfinite(boxes).all(dim=-1)
    return finite & (w >= min_size) & (h >= min_size)


# =========================================================
# IoU / GIoU
# =========================================================

def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor):
    area1 = box_area(boxes1)  # [N]
    area2 = box_area(boxes2)  # [M]

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])   # [N, M, 2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])   # [N, M, 2]

    wh = (rb - lt).clamp(min=0)                          # [N, M, 2]
    inter = wh[..., 0] * wh[..., 1]                      # [N, M]

    union = area1[:, None] + area2 - inter
    iou = inter / union.clamp(min=1e-6)
    return iou, union


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])   # [N, M, 2]
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])   # [N, M, 2]

    wh = (rb - lt).clamp(min=0)
    area = wh[..., 0] * wh[..., 1]

    return iou - (area - union) / area.clamp(min=1e-6)


def matched_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.shape != boxes2.shape:
        raise ValueError(f"Shape mismatch: {boxes1.shape} vs {boxes2.shape}")

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    union = area1 + area2 - inter
    return inter / union.clamp(min=1e-6)


def matched_generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.shape != boxes2.shape:
        raise ValueError(f"Shape mismatch: {boxes1.shape} vs {boxes2.shape}")

    iou = matched_box_iou(boxes1, boxes2)

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt_inter = torch.max(boxes1[:, :2], boxes2[:, :2])
    rb_inter = torch.min(boxes1[:, 2:], boxes2[:, 2:])
    wh_inter = (rb_inter - lt_inter).clamp(min=0)
    inter = wh_inter[:, 0] * wh_inter[:, 1]
    union = area1 + area2 - inter

    lt_enclose = torch.min(boxes1[:, :2], boxes2[:, :2])
    rb_enclose = torch.max(boxes1[:, 2:], boxes2[:, 2:])
    wh_enclose = (rb_enclose - lt_enclose).clamp(min=0)
    area_enclose = wh_enclose[:, 0] * wh_enclose[:, 1]

    giou = iou - (area_enclose - union) / area_enclose.clamp(min=1e-6)
    return giou


# =========================================================
# Small helpers
# =========================================================

def box_center(boxes_xyxy: torch.Tensor) -> torch.Tensor:
    cx = (boxes_xyxy[..., 0] + boxes_xyxy[..., 2]) * 0.5
    cy = (boxes_xyxy[..., 1] + boxes_xyxy[..., 3]) * 0.5
    return torch.stack([cx, cy], dim=-1)


def box_size(boxes_xyxy: torch.Tensor) -> torch.Tensor:
    w = boxes_xyxy[..., 2] - boxes_xyxy[..., 0]
    h = boxes_xyxy[..., 3] - boxes_xyxy[..., 1]
    return torch.stack([w, h], dim=-1)


# =========================================================
# Debug test
# =========================================================

if __name__ == "__main__":
    print("=== bbox_ops.py test ===")

    boxes_xywh = torch.tensor([
        [10.0, 20.0, 30.0, 40.0],
        [50.0, 60.0, 20.0, 10.0],
    ])

    boxes_xyxy = box_xywh_to_xyxy(boxes_xywh)
    print("xywh -> xyxy:\n", boxes_xyxy)

    boxes_cxcywh = box_xyxy_to_cxcywh(boxes_xyxy)
    print("xyxy -> cxcywh:\n", boxes_cxcywh)

    recon_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh)
    print("cxcywh -> xyxy:\n", recon_xyxy)

    norm_boxes = normalize_boxes_xyxy(boxes_xyxy, image_size=(256, 256))
    print("normalized xyxy:\n", norm_boxes)

    denorm_boxes = denormalize_boxes_xyxy(norm_boxes, image_size=(256, 256))
    print("denormalized xyxy:\n", denorm_boxes)

    other_boxes = torch.tensor([
        [15.0, 25.0, 35.0, 45.0],
        [45.0, 55.0, 75.0, 75.0],
    ])

    iou = matched_box_iou(boxes_xyxy, other_boxes)
    giou = matched_generalized_box_iou(boxes_xyxy, other_boxes)

    print("matched IoU:\n", iou)
    print("matched GIoU:\n", giou)

    print("valid xyxy:\n", is_valid_box_xyxy(boxes_xyxy))
    print("area:\n", box_area(boxes_xyxy)) """


# stage 2 : TGSN + box head (box head is trainable, backbone and TGSN frozen)
# utils/bbox_ops.py

from __future__ import annotations

from typing import Tuple

import torch


def _safe_clone(boxes: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(
        boxes.clone(),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )


def box_xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    x = boxes[..., 0]
    y = boxes[..., 1]
    w = boxes[..., 2]
    h = boxes[..., 3]
    return torch.stack([x, y, x + w, y + h], dim=-1)


def box_xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    x1 = boxes[..., 0]
    y1 = boxes[..., 1]
    x2 = boxes[..., 2]
    y2 = boxes[..., 3]
    return torch.stack([x1, y1, x2 - x1, y2 - y1], dim=-1)


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    cx = boxes[..., 0]
    cy = boxes[..., 1]
    w = boxes[..., 2]
    h = boxes[..., 3]

    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    x1 = boxes[..., 0]
    y1 = boxes[..., 1]
    x2 = boxes[..., 2]
    y2 = boxes[..., 3]

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = x2 - x1
    h = y2 - y1
    return torch.stack([cx, cy, w, h], dim=-1)


def normalize_boxes_xyxy(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes / scale.clamp_min(1e-6)


def denormalize_boxes_xyxy(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes * scale


def normalize_boxes_cxcywh(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes / scale.clamp_min(1e-6)


def denormalize_boxes_cxcywh(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes * scale


def clamp_boxes_xyxy(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    h, w = image_size

    x1 = boxes[..., 0].clamp(min=0.0, max=float(w - 1))
    y1 = boxes[..., 1].clamp(min=0.0, max=float(h - 1))
    x2 = boxes[..., 2].clamp(min=0.0, max=float(w - 1))
    y2 = boxes[..., 3].clamp(min=0.0, max=float(h - 1))

    x_min = torch.minimum(x1, x2)
    x_max = torch.maximum(x1, x2)
    y_min = torch.minimum(y1, y2)
    y_max = torch.maximum(y1, y2)

    return torch.stack([x_min, y_min, x_max, y_max], dim=-1)


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    w = (boxes[..., 2] - boxes[..., 0]).clamp(min=0.0)
    h = (boxes[..., 3] - boxes[..., 1]).clamp(min=0.0)
    return w * h


def is_valid_box_xyxy(boxes: torch.Tensor, min_size: float = 1.0) -> torch.Tensor:
    boxes_safe = torch.nan_to_num(boxes, nan=0.0, posinf=1.0, neginf=0.0)
    w = boxes_safe[..., 2] - boxes_safe[..., 0]
    h = boxes_safe[..., 3] - boxes_safe[..., 1]
    finite = torch.isfinite(boxes).all(dim=-1)
    return finite & (w >= min_size) & (h >= min_size)


def is_valid_box_cxcywh(boxes: torch.Tensor, min_size: float = 1.0) -> torch.Tensor:
    boxes_safe = torch.nan_to_num(boxes, nan=0.0, posinf=1.0, neginf=0.0)
    w = boxes_safe[..., 2]
    h = boxes_safe[..., 3]
    finite = torch.isfinite(boxes).all(dim=-1)
    return finite & (w >= min_size) & (h >= min_size)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor):
    boxes1 = _safe_clone(boxes1)
    boxes2 = _safe_clone(boxes2)

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.maximum(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]

    union = area1[:, None] + area2 - inter
    union = union.clamp_min(1e-6)

    iou = inter / union
    return torch.nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0), union


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    boxes1 = _safe_clone(boxes1)
    boxes2 = _safe_clone(boxes2)

    iou, union = box_iou(boxes1, boxes2)

    lt = torch.minimum(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.maximum(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0.0)
    area = (wh[..., 0] * wh[..., 1]).clamp_min(1e-6)

    giou = iou - (area - union) / area
    return torch.nan_to_num(giou, nan=0.0, posinf=0.0, neginf=0.0)


def matched_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    boxes1 = _safe_clone(boxes1)
    boxes2 = _safe_clone(boxes2)

    x1 = torch.maximum(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.maximum(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.minimum(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.minimum(boxes1[..., 3], boxes2[..., 3])

    inter_w = (x2 - x1).clamp(min=0.0)
    inter_h = (y2 - y1).clamp(min=0.0)
    inter = inter_w * inter_h

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    union = (area1 + area2 - inter).clamp_min(1e-6)
    iou = inter / union
    return torch.nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)


def matched_generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    boxes1 = _safe_clone(boxes1)
    boxes2 = _safe_clone(boxes2)

    x1 = torch.maximum(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.maximum(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.minimum(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.minimum(boxes1[..., 3], boxes2[..., 3])

    inter_w = (x2 - x1).clamp(min=0.0)
    inter_h = (y2 - y1).clamp(min=0.0)
    inter = inter_w * inter_h

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)
    union = (area1 + area2 - inter).clamp_min(1e-6)
    iou = inter / union

    cx1 = torch.minimum(boxes1[..., 0], boxes2[..., 0])
    cy1 = torch.minimum(boxes1[..., 1], boxes2[..., 1])
    cx2 = torch.maximum(boxes1[..., 2], boxes2[..., 2])
    cy2 = torch.maximum(boxes1[..., 3], boxes2[..., 3])

    c_w = (cx2 - cx1).clamp_min(1e-6)
    c_h = (cy2 - cy1).clamp_min(1e-6)
    area_c = c_w * c_h

    giou = iou - (area_c - union) / area_c.clamp_min(1e-6)
    return torch.nan_to_num(giou, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)


def box_center_distance(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    boxes1 = _safe_clone(boxes1)
    boxes2 = _safe_clone(boxes2)

    c1 = 0.5 * (boxes1[..., 0:2] + boxes1[..., 2:4])
    c2 = 0.5 * (boxes2[..., 0:2] + boxes2[..., 2:4])
    return torch.norm(c1 - c2, dim=-1)


def clip_cxcywh_unit(boxes: torch.Tensor, min_size: float = 0.05, max_size: float = 1.0) -> torch.Tensor:
    boxes = _safe_clone(boxes)
    cx = boxes[..., 0].clamp(0.0, 1.0)
    cy = boxes[..., 1].clamp(0.0, 1.0)
    w = boxes[..., 2].clamp(min_size, max_size)
    h = boxes[..., 3].clamp(min_size, max_size)
    return torch.stack([cx, cy, w, h], dim=-1)