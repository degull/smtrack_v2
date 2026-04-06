# utils/bbox_ops.py

from __future__ import annotations

from typing import Tuple

import torch


# =========================================================
# Basic box format conversion
# =========================================================

def box_xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """
    Convert boxes from [x, y, w, h] to [x1, y1, x2, y2].

    Args:
        boxes: Tensor [..., 4]

    Returns:
        Tensor [..., 4]
    """
    x, y, w, h = boxes.unbind(dim=-1)
    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """
    Convert boxes from [x1, y1, x2, y2] to [x, y, w, h].

    Args:
        boxes: Tensor [..., 4]

    Returns:
        Tensor [..., 4]
    """
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    w = x2 - x1
    h = y2 - y1
    return torch.stack([x1, y1, w, h], dim=-1)


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """
    Convert boxes from [cx, cy, w, h] to [x1, y1, x2, y2].

    Args:
        boxes: Tensor [..., 4]

    Returns:
        Tensor [..., 4]
    """
    cx, cy, w, h = boxes.unbind(dim=-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """
    Convert boxes from [x1, y1, x2, y2] to [cx, cy, w, h].

    Args:
        boxes: Tensor [..., 4]

    Returns:
        Tensor [..., 4]
    """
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
    """
    Normalize xyxy boxes by image size.

    Args:
        boxes: Tensor [..., 4] in pixel coords
        image_size: (H, W)

    Returns:
        Tensor [..., 4] in [0, 1]
    """
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes / scale


def denormalize_boxes_xyxy(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    """
    Denormalize xyxy boxes from [0,1] to pixel coords.

    Args:
        boxes: Tensor [..., 4]
        image_size: (H, W)

    Returns:
        Tensor [..., 4]
    """
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes * scale


def normalize_boxes_cxcywh(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    """
    Normalize cxcywh boxes by image size.

    Args:
        boxes: Tensor [..., 4] in pixel coords
        image_size: (H, W)

    Returns:
        Tensor [..., 4] in [0, 1]
    """
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes / scale


def denormalize_boxes_cxcywh(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    """
    Denormalize cxcywh boxes from [0,1] to pixel coords.

    Args:
        boxes: Tensor [..., 4]
        image_size: (H, W)

    Returns:
        Tensor [..., 4]
    """
    h, w = image_size
    scale = boxes.new_tensor([w, h, w, h])
    return boxes * scale


# =========================================================
# Clamp / validity
# =========================================================

def clamp_boxes_xyxy(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    """
    Clamp xyxy boxes into image boundary.

    Args:
        boxes: Tensor [..., 4]
        image_size: (H, W)

    Returns:
        clamped boxes
    """
    h, w = image_size
    x1 = boxes[..., 0].clamp(min=0, max=w - 1)
    y1 = boxes[..., 1].clamp(min=0, max=h - 1)
    x2 = boxes[..., 2].clamp(min=0, max=w - 1)
    y2 = boxes[..., 3].clamp(min=0, max=h - 1)
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    """
    Compute area of xyxy boxes.

    Args:
        boxes: Tensor [..., 4]

    Returns:
        area: Tensor [...]
    """
    w = (boxes[..., 2] - boxes[..., 0]).clamp(min=0)
    h = (boxes[..., 3] - boxes[..., 1]).clamp(min=0)
    return w * h


def is_valid_box_xyxy(boxes: torch.Tensor, min_size: float = 1.0) -> torch.Tensor:
    """
    Check valid xyxy boxes.

    Args:
        boxes: Tensor [..., 4]

    Returns:
        bool Tensor [...]
    """
    w = boxes[..., 2] - boxes[..., 0]
    h = boxes[..., 3] - boxes[..., 1]
    finite = torch.isfinite(boxes).all(dim=-1)
    return finite & (w >= min_size) & (h >= min_size)


def is_valid_box_cxcywh(boxes: torch.Tensor, min_size: float = 1.0) -> torch.Tensor:
    """
    Check valid cxcywh boxes.

    Args:
        boxes: Tensor [..., 4]

    Returns:
        bool Tensor [...]
    """
    w = boxes[..., 2]
    h = boxes[..., 3]
    finite = torch.isfinite(boxes).all(dim=-1)
    return finite & (w >= min_size) & (h >= min_size)


# =========================================================
# IoU / GIoU
# =========================================================

def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor):
    """
    Pairwise IoU between two sets of xyxy boxes.

    Args:
        boxes1: Tensor [N, 4]
        boxes2: Tensor [M, 4]

    Returns:
        iou: Tensor [N, M]
        union: Tensor [N, M]
    """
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
    """
    Pairwise generalized IoU between two sets of xyxy boxes.

    Args:
        boxes1: Tensor [N, 4]
        boxes2: Tensor [M, 4]

    Returns:
        giou: Tensor [N, M]
    """
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])   # [N, M, 2]
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])   # [N, M, 2]

    wh = (rb - lt).clamp(min=0)
    area = wh[..., 0] * wh[..., 1]

    return iou - (area - union) / area.clamp(min=1e-6)


def matched_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    IoU for matched box pairs.

    Args:
        boxes1: Tensor [N, 4]
        boxes2: Tensor [N, 4]

    Returns:
        iou: Tensor [N]
    """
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
    """
    GIoU for matched box pairs.

    Args:
        boxes1: Tensor [N, 4]
        boxes2: Tensor [N, 4]

    Returns:
        giou: Tensor [N]
    """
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
    """
    Get box centers from xyxy.

    Args:
        boxes_xyxy: Tensor [..., 4]

    Returns:
        centers: Tensor [..., 2]
    """
    cx = (boxes_xyxy[..., 0] + boxes_xyxy[..., 2]) * 0.5
    cy = (boxes_xyxy[..., 1] + boxes_xyxy[..., 3]) * 0.5
    return torch.stack([cx, cy], dim=-1)


def box_size(boxes_xyxy: torch.Tensor) -> torch.Tensor:
    """
    Get box width/height from xyxy.

    Args:
        boxes_xyxy: Tensor [..., 4]

    Returns:
        sizes: Tensor [..., 2]
    """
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
    print("area:\n", box_area(boxes_xyxy))