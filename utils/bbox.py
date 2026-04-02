from typing import Tuple

import torch


def gaussian_label_map(
    box_xyxy: torch.Tensor,
    feat_h: int,
    feat_w: int,
    sigma_scale: float = 0.25,
) -> torch.Tensor:
    """
    box_xyxy: [B, 4] normalized [0,1]
    return: [B, 1, feat_h, feat_w]
    """
    B = box_xyxy.size(0)
    device = box_xyxy.device

    x1, y1, x2, y2 = box_xyxy[:, 0], box_xyxy[:, 1], box_xyxy[:, 2], box_xyxy[:, 3]
    cx = (x1 + x2) * 0.5 * feat_w
    cy = (y1 + y2) * 0.5 * feat_h
    bw = (x2 - x1) * feat_w
    bh = (y2 - y1) * feat_h
    sigma = ((bw + bh) * 0.5 * sigma_scale).clamp(min=1.0)

    yy, xx = torch.meshgrid(
        torch.arange(feat_h, device=device),
        torch.arange(feat_w, device=device),
        indexing="ij",
    )
    xx = xx.float()[None, :, :]
    yy = yy.float()[None, :, :]

    heat = torch.exp(-((xx - cx[:, None, None]) ** 2 + (yy - cy[:, None, None]) ** 2) / (2 * sigma[:, None, None] ** 2))
    return heat.unsqueeze(1)


def decode_box_from_map(
    cls_map: torch.Tensor,
    off_map: torch.Tensor,
    size_map: torch.Tensor,
) -> torch.Tensor:
    """
    cls_map:  [B, 1, H, W]
    off_map:  [B, 2, H, W]
    size_map: [B, 2, H, W]

    return:
        boxes: [B, 4] normalized xyxy
    """
    B, _, H, W = cls_map.shape

    # channel dimension 제거
    cls_flat = cls_map.squeeze(1).reshape(B, -1)   # [B, H*W]
    idx = cls_flat.argmax(dim=-1)                  # [B]

    ys = idx // W
    xs = idx % W

    boxes = []
    for b in range(B):
        x = xs[b].long()
        y = ys[b].long()

        off_x = off_map[b, 0, y, x]
        off_y = off_map[b, 1, y, x]
        bw = size_map[b, 0, y, x]
        bh = size_map[b, 1, y, x]

        cx = (x.float() + off_x) / W
        cy = (y.float() + off_y) / H
        half_w = bw * 0.5
        half_h = bh * 0.5

        x1 = (cx - half_w).clamp(0.0, 1.0)
        y1 = (cy - half_h).clamp(0.0, 1.0)
        x2 = (cx + half_w).clamp(0.0, 1.0)
        y2 = (cy + half_h).clamp(0.0, 1.0)

        boxes.append(torch.stack([x1, y1, x2, y2], dim=0))

    return torch.stack(boxes, dim=0)  # [B, 4]


def make_regression_targets(box_xyxy: torch.Tensor, feat_h: int, feat_w: int):
    """
    box_xyxy: [B,4] normalized
    return:
      offset_target [B,2,H,W]
      size_target   [B,2,H,W]
      center_index  [B,2] (y,x)
    """
    B = box_xyxy.shape[0]
    off = torch.zeros(B, 2, feat_h, feat_w, device=box_xyxy.device)
    size = torch.zeros(B, 2, feat_h, feat_w, device=box_xyxy.device)
    centers = []

    for b in range(B):
        x1, y1, x2, y2 = box_xyxy[b]
        cx = ((x1 + x2) * 0.5 * feat_w).clamp(0, feat_w - 1e-4)
        cy = ((y1 + y2) * 0.5 * feat_h).clamp(0, feat_h - 1e-4)
        xi = int(cx.item())
        yi = int(cy.item())
        off[b, 0, yi, xi] = cx - xi
        off[b, 1, yi, xi] = cy - yi
        size[b, 0, yi, xi] = (x2 - x1).clamp(0.0, 1.0)
        size[b, 1, yi, xi] = (y2 - y1).clamp(0.0, 1.0)
        centers.append(torch.tensor([yi, xi], device=box_xyxy.device))
    return off, size, torch.stack(centers, dim=0)


if __name__ == "__main__":
    gt = torch.tensor([[0.2, 0.3, 0.5, 0.7]])
    heat = gaussian_label_map(gt, 16, 16)
    off, size, centers = make_regression_targets(gt, 16, 16)
    pred_box = decode_box_from_map(heat, off, size)
    print("[bbox.py] heat:", heat.shape)
    print("[bbox.py] centers:", centers)
    print("[bbox.py] decoded box:", pred_box)