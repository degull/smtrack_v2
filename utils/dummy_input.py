# utils/dummy_input.py
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from typing import Tuple, Dict, Any
import torch


# =========================================================
# 기본 이미지 생성
# =========================================================

def get_dummy_images(
    batch_size: int = 2,
    channels: int = 3,
    height: int = 256,
    width: int = 256,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Create dummy image tensor.

    Returns:
        images: [B, C, H, W]
    """
    return torch.randn(batch_size, channels, height, width, device=device)


# =========================================================
# Template / Search 생성
# =========================================================

def get_dummy_template_search(
    batch_size: int,
    template_size: int,
    search_size: int,
    channels: int = 3,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create dummy template and search images.

    Returns:
        template: [B, C, Ht, Wt]
        search:   [B, C, Hs, Ws]
    """
    template = torch.randn(
        batch_size, channels, template_size, template_size, device=device
    )
    search = torch.randn(
        batch_size, channels, search_size, search_size, device=device
    )
    return template, search


# =========================================================
# Bounding Box 생성
# =========================================================

def get_dummy_bboxes(
    batch_size: int,
    format: str = "cxcywh",
    device: str = "cpu",
) -> torch.Tensor:
    """
    Create dummy bounding boxes.

    Supported formats:
        - "cxcywh" : center_x, center_y, width, height (normalized 0~1)
        - "xyxy"   : x1, y1, x2, y2 (normalized 0~1)

    Returns:
        bboxes: [B, 4]
    """

    # center format
    cx = torch.rand(batch_size, 1, device=device)
    cy = torch.rand(batch_size, 1, device=device)
    w = torch.rand(batch_size, 1, device=device) * 0.5
    h = torch.rand(batch_size, 1, device=device) * 0.5

    if format == "cxcywh":
        return torch.cat([cx, cy, w, h], dim=1)

    elif format == "xyxy":
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return torch.cat([x1, y1, x2, y2], dim=1)

    else:
        raise ValueError(f"Unsupported bbox format: {format}")


# =========================================================
# Full Tracking Input 생성
# =========================================================

def get_dummy_tracking_inputs(
    batch_size: int,
    template_size: int,
    search_size: int,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Create full dummy input dictionary for tracking model.

    Returns:
        {
            "template": [B, C, Ht, Wt],
            "search":   [B, C, Hs, Ws],
            "bbox":     [B, 4]
        }
    """

    template, search = get_dummy_template_search(
        batch_size=batch_size,
        template_size=template_size,
        search_size=search_size,
        device=device,
    )

    bbox = get_dummy_bboxes(batch_size, format="cxcywh", device=device)

    return {
        "template": template,
        "search": search,
        "bbox": bbox,
    }


# =========================================================
# Config 기반 생성 (가장 많이 사용)
# =========================================================

def get_dummy_from_config(cfg, device: str = "cpu") -> Dict[str, Any]:
    """
    Create dummy inputs using config.

    Args:
        cfg: Config object

    Returns:
        dict with template, search, bbox
    """
    return get_dummy_tracking_inputs(
        batch_size=cfg.train.batch_size,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        device=device,
    )


# =========================================================
# Debug / Standalone Test
# =========================================================

if __name__ == "__main__":
    from configs.default import get_config

    cfg = get_config()

    data = get_dummy_from_config(cfg)

    print("Template shape:", data["template"].shape)
    print("Search shape  :", data["search"].shape)
    print("BBox shape    :", data["bbox"].shape)

    # expected:
    # template: [B, 3, 128, 128]
    # search  : [B, 3, 256, 256]
    # bbox    : [B, 4]