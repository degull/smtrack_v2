import torch
import torch.nn as nn


def box_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    boxes1, boxes2: [B, 4] in xyxy, normalized or absolute both okay
    """
    x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
    y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
    x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
    y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

    inter_w = (x2 - x1).clamp(min=0)
    inter_h = (y2 - y1).clamp(min=0)
    inter = inter_w * inter_h

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    union = area1 + area2 - inter + 1e-6

    iou = inter / union
    return iou


def generalized_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    boxes1, boxes2: [B, 4] in xyxy
    """
    iou = box_iou_xyxy(boxes1, boxes2)

    xc1 = torch.min(boxes1[:, 0], boxes2[:, 0])
    yc1 = torch.min(boxes1[:, 1], boxes2[:, 1])
    xc2 = torch.max(boxes1[:, 2], boxes2[:, 2])
    yc2 = torch.max(boxes1[:, 3], boxes2[:, 3])

    area_c = (xc2 - xc1).clamp(min=0) * (yc2 - yc1).clamp(min=0) + 1e-6

    x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
    y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
    x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
    y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    union = area1 + area2 - inter + 1e-6

    giou = iou - (area_c - union) / area_c
    return giou


class GIoULoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        giou = generalized_iou_xyxy(pred_boxes, target_boxes)
        loss = 1.0 - giou
        return loss.mean()


if __name__ == "__main__":
    pred = torch.tensor([
        [0.1, 0.1, 0.6, 0.6],
        [0.2, 0.2, 0.8, 0.8],
    ], dtype=torch.float32)

    gt = torch.tensor([
        [0.15, 0.15, 0.65, 0.65],
        [0.1, 0.1, 0.7, 0.7],
    ], dtype=torch.float32)

    iou = box_iou_xyxy(pred, gt)
    giou = generalized_iou_xyxy(pred, gt)
    loss = GIoULoss()(pred, gt)

    print("[iou.py] iou:", iou)
    print("[iou.py] giou:", giou)
    print("[iou.py] giou loss:", float(loss))