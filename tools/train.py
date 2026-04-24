""" # stage1
# tools/train.py

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from configs.default import get_config
from datasets.tracking_dataset import (
    GOT10KTrackingDataset,
    build_default_bbox_pair_transform,
    ensure_pil_rgb,
    sample_target,
    clip_box_xywh,
)
from losses.tracking_loss import build_tracking_loss_from_config
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.bbox_ops import box_cxcywh_to_xyxy, matched_box_iou
from utils.misc import (
    AverageMeter,
    compute_eta,
    ensure_dir,
    format_time,
    get_device,
    set_seed,
)


# =========================================================
# Basic utils
# =========================================================

def open_image_rgb(path: str) -> Image.Image:
    return ensure_pil_rgb(Image.open(path).convert("RGB"))


def denormalize_image_tensor(
    x: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    x = x * std_t + mean_t
    return x.clamp(0.0, 1.0)


def tensor_to_pil_image(x: torch.Tensor) -> Image.Image:
    x = x.detach().cpu().float().clamp(0.0, 1.0)
    x = (x * 255.0).round().byte()
    x = x.permute(1, 2, 0).numpy()
    return Image.fromarray(x, mode="RGB")


# =========================================================
# Visualization helpers
# =========================================================

def format_metrics_lines(metrics: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    for k, v in metrics.items():
        if isinstance(v, float):
            lines.append(f"{k}: {v:.4f}")
        elif isinstance(v, int):
            lines.append(f"{k}: {v}")
        else:
            lines.append(f"{k}: {v}")
    return lines


def save_metrics_text(save_path: str, metrics: Dict[str, Any]) -> None:
    txt_path = os.path.splitext(save_path)[0] + "_metrics.txt"
    json_path = os.path.splitext(save_path)[0] + "_metrics.json"

    with open(txt_path, "w", encoding="utf-8") as f:
        for line in format_metrics_lines(metrics):
            f.write(line + "\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def draw_metrics_panel(
    draw: ImageDraw.ImageDraw,
    metrics: Dict[str, Any],
    x: int = 6,
    y: int = 6,
    line_height: int = 16,
    pad: int = 6,
):
    lines = format_metrics_lines(metrics)
    if len(lines) == 0:
        return

    max_chars = max(len(s) for s in lines)
    panel_w = max(200, max_chars * 8 + pad * 2)
    panel_h = len(lines) * line_height + pad * 2

    draw.rectangle(
        [x, y, x + panel_w, y + panel_h],
        fill=(0, 0, 0),
        outline=(255, 255, 255),
        width=1,
    )

    for i, line in enumerate(lines):
        draw.text((x + pad, y + pad + i * line_height), line, fill=(255, 255, 0))


def draw_boxes_on_search_image(
    search_tensor: torch.Tensor,
    gt_box_norm: torch.Tensor,
    pred_box_norm: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    save_path: str,
    title_text: str = "",
    metrics: Optional[Dict[str, Any]] = None,
) -> None:
    img = denormalize_image_tensor(search_tensor, mean, std)
    img_pil = tensor_to_pil_image(img).convert("RGB")
    draw = ImageDraw.Draw(img_pil)

    size = img_pil.size[0]
    gt_xyxy = (box_cxcywh_to_xyxy(gt_box_norm.unsqueeze(0)).squeeze(0) * size).detach().cpu()
    pred_xyxy = (box_cxcywh_to_xyxy(pred_box_norm.unsqueeze(0)).squeeze(0) * size).detach().cpu()

    draw.rectangle([float(v) for v in gt_xyxy.tolist()], outline=(0, 255, 0), width=3)
    draw.rectangle([float(v) for v in pred_xyxy.tolist()], outline=(255, 0, 0), width=3)

    if title_text:
        draw.rectangle([5, size - 28, min(size - 5, 5 + len(title_text) * 8), size - 5], fill=(0, 0, 0))
        draw.text((8, size - 24), title_text, fill=(255, 255, 255))

    if metrics is not None:
        draw_metrics_panel(draw, metrics, x=6, y=6)
        save_metrics_text(save_path, metrics)

    img_pil.save(save_path)


def normalize_map_tensor(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    x = x - x.min()
    x = x / x.max().clamp(min=1e-6)
    return x


def tensor_hw_to_overlay(
    search_tensor: torch.Tensor,
    heatmap_2d: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    out_size: int,
    alpha: float = 0.45,
) -> np.ndarray:
    search_vis = denormalize_image_tensor(search_tensor, mean, std)
    search_np = search_vis.detach().cpu().permute(1, 2, 0).numpy()

    heat_up = F.interpolate(
        heatmap_2d.unsqueeze(0).unsqueeze(0),
        size=(out_size, out_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    heat_up = normalize_map_tensor(heat_up).detach().cpu().numpy()
    cmap = plt.get_cmap("jet")
    heat_rgb = cmap(heat_up)[..., :3]
    overlay = (1.0 - alpha) * search_np + alpha * heat_rgb
    return np.clip(overlay, 0.0, 1.0)


def save_overlay_with_box(
    np_img: np.ndarray,
    gt_box_norm: torch.Tensor,
    save_path: str,
    title: str,
) -> None:
    pil = Image.fromarray((np_img * 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)

    size = pil.size[0]
    gt_xyxy = (box_cxcywh_to_xyxy(gt_box_norm.unsqueeze(0)).squeeze(0) * size).detach().cpu()
    draw.rectangle([float(v) for v in gt_xyxy.tolist()], outline=(0, 255, 0), width=3)
    draw.text((6, 6), title, fill=(255, 255, 255))
    pil.save(save_path)


@torch.no_grad()
def save_tgsn_probe_visualization(
    outputs: Dict[str, Any],
    search_tensor: torch.Tensor,
    gt_box_norm: torch.Tensor,
    cfg,
    save_dir: str,
    prefix: str,
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_dir(save_dir)

    tgsn_aux = outputs.get("tgsn_aux", None)
    search_grid = outputs.get("search_grid", None)

    if tgsn_aux is None or search_grid is None:
        return

    gh, gw = search_grid
    out_size = search_tensor.shape[-1]

    gate = tgsn_aux.get("gate", None)
    similarity = tgsn_aux.get("similarity", None)
    search_token_mask = tgsn_aux.get("search_token_mask", None)

    if gate is None or similarity is None:
        return

    gate_map = gate[0].squeeze(-1).view(gh, gw)
    sim_map = similarity[0].squeeze(-1).view(gh, gw)

    maps = {
        "gate": normalize_map_tensor(gate_map),
        "similarity": normalize_map_tensor(sim_map),
    }

    if search_token_mask is not None:
        maps["gt_token_mask"] = search_token_mask[0].view(gh, gw).float()

    metrics = {
        "gate_target_mean": float(tgsn_aux.get("gate_target_mean", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("gate_target_mean", None)) else 0.0,
        "gate_bg_mean": float(tgsn_aux.get("gate_bg_mean", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("gate_bg_mean", None)) else 0.0,
        "gate_separation": float(tgsn_aux.get("gate_separation", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("gate_separation", None)) else 0.0,
        "sim_target_mean": float(tgsn_aux.get("sim_target_mean", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("sim_target_mean", None)) else 0.0,
        "sim_bg_mean": float(tgsn_aux.get("sim_bg_mean", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("sim_bg_mean", None)) else 0.0,
        "sim_separation": float(tgsn_aux.get("sim_separation", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("sim_separation", None)) else 0.0,
    }

    if extra_metrics is not None:
        metrics.update(extra_metrics)

    for name, tmap in maps.items():
        overlay = tensor_hw_to_overlay(search_tensor, tmap, cfg.data.mean, cfg.data.std, out_size)
        overlay_path = os.path.join(save_dir, f"{prefix}_{name}_overlay.png")
        save_overlay_with_box(
            overlay,
            gt_box_norm.detach().cpu(),
            overlay_path,
            f"{name} + GT",
        )
        save_metrics_text(overlay_path, metrics)

        plt.figure(figsize=(5, 5))
        plt.imshow(tmap.detach().cpu().numpy(), cmap="jet")
        plt.colorbar()
        plt.title(name)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}_{name}_map.png"))
        plt.close()

    panel = Image.new("RGB", (440, 300), color=(0, 0, 0))
    draw = ImageDraw.Draw(panel)
    draw_metrics_panel(draw, metrics, x=10, y=10, line_height=18, pad=8)
    panel.save(os.path.join(save_dir, f"{prefix}_metrics_panel.png"))

    with open(os.path.join(save_dir, f"{prefix}_tgsn_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


# =========================================================
# Safe numeric helpers
# =========================================================

def safe_nan_to_num(x: torch.Tensor, nan: float = 0.0, posinf: float = 1.0, neginf: float = 0.0) -> torch.Tensor:
    return torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)


def sanitize_cxcywh_unit(
    boxes: torch.Tensor,
    min_size: float = 0.05,
    max_size: float = 1.0,
) -> torch.Tensor:
    boxes = safe_nan_to_num(boxes, nan=0.5, posinf=1.0, neginf=0.0)
    boxes = boxes.clone()
    boxes[:, 0:2] = boxes[:, 0:2].clamp(0.0, 1.0)
    boxes[:, 2:4] = boxes[:, 2:4].clamp(min=min_size, max=max_size)
    return boxes


def sanitize_xywh_img(
    boxes_xywh: torch.Tensor,
    image_sizes: torch.Tensor,
    min_size: float = 2.0,
) -> torch.Tensor:
    boxes = safe_nan_to_num(boxes_xywh, nan=0.0, posinf=0.0, neginf=0.0).clone()
    W = image_sizes[:, 0]
    H = image_sizes[:, 1]

    boxes[:, 2] = boxes[:, 2].clamp(min=min_size)
    boxes[:, 3] = boxes[:, 3].clamp(min=min_size)

    boxes[:, 0] = torch.max(torch.zeros_like(boxes[:, 0]), torch.min(boxes[:, 0], W - 1.0))
    boxes[:, 1] = torch.max(torch.zeros_like(boxes[:, 1]), torch.min(boxes[:, 1], H - 1.0))

    x2 = torch.min(boxes[:, 0] + boxes[:, 2], W)
    y2 = torch.min(boxes[:, 1] + boxes[:, 3], H)

    boxes[:, 2] = (x2 - boxes[:, 0]).clamp(min=min_size)
    boxes[:, 3] = (y2 - boxes[:, 1]).clamp(min=min_size)

    boxes[:, 0] = torch.min(boxes[:, 0], W - boxes[:, 2])
    boxes[:, 1] = torch.min(boxes[:, 1], H - boxes[:, 3])

    boxes[:, 0] = boxes[:, 0].clamp(min=0.0)
    boxes[:, 1] = boxes[:, 1].clamp(min=0.0)
    return boxes


def safe_box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    boxes = sanitize_cxcywh_unit(boxes)
    return box_cxcywh_to_xyxy(boxes)


def compute_batch_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    pred_xyxy = safe_box_cxcywh_to_xyxy(pred_boxes)
    target_xyxy = safe_box_cxcywh_to_xyxy(target_boxes)
    return matched_box_iou(pred_xyxy, target_xyxy).clamp(0.0, 1.0)


def compute_batch_iou_xywh(pred_boxes_xywh: torch.Tensor, target_boxes_xywh: torch.Tensor) -> torch.Tensor:
    pred_boxes_xywh = safe_nan_to_num(pred_boxes_xywh, nan=0.0, posinf=0.0, neginf=0.0)
    target_boxes_xywh = safe_nan_to_num(target_boxes_xywh, nan=0.0, posinf=0.0, neginf=0.0)

    pred_xyxy = torch.stack(
        [
            pred_boxes_xywh[:, 0],
            pred_boxes_xywh[:, 1],
            pred_boxes_xywh[:, 0] + pred_boxes_xywh[:, 2],
            pred_boxes_xywh[:, 1] + pred_boxes_xywh[:, 3],
        ],
        dim=-1,
    )

    tgt_xyxy = torch.stack(
        [
            target_boxes_xywh[:, 0],
            target_boxes_xywh[:, 1],
            target_boxes_xywh[:, 0] + target_boxes_xywh[:, 2],
            target_boxes_xywh[:, 1] + target_boxes_xywh[:, 3],
        ],
        dim=-1,
    )
    return matched_box_iou(pred_xyxy, tgt_xyxy).clamp(0.0, 1.0)


def build_quality_targets(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        iou = compute_batch_iou(pred_boxes.detach(), target_boxes.detach())
        if valid_mask.ndim == 2:
            valid = valid_mask.float().view(-1)
        else:
            valid = valid_mask.float()
        quality = (iou * valid).unsqueeze(-1)
    return safe_nan_to_num(quality, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def smooth_box_update(
    prev_box: torch.Tensor,
    pred_box: torch.Tensor,
    alpha: float = 0.30,
    max_center_shift: float = 0.12,
    min_scale: float = 0.85,
    max_scale: float = 1.20,
) -> torch.Tensor:
    prev_box = sanitize_cxcywh_unit(prev_box)
    pred_box = sanitize_cxcywh_unit(pred_box)

    prev_c = prev_box[:, 0:2]
    prev_s = prev_box[:, 2:4]

    pred_c = pred_box[:, 0:2]
    pred_s = pred_box[:, 2:4]

    delta_c = (pred_c - prev_c).clamp(-max_center_shift, max_center_shift)
    scale_ratio = (pred_s / prev_s.clamp(min=1e-6)).clamp(min_scale, max_scale)

    new_c = prev_c + alpha * delta_c
    new_s = prev_s * ((1.0 - alpha) + alpha * scale_ratio)

    fused = torch.cat([new_c, new_s], dim=-1)
    return sanitize_cxcywh_unit(fused)


def size_aspect_stability_loss(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
    aspect_weight: float = 0.5,
) -> torch.Tensor:
    pred_boxes = sanitize_cxcywh_unit(pred_boxes)
    target_boxes = sanitize_cxcywh_unit(target_boxes)

    pred_w = pred_boxes[:, 2].clamp(min=1e-4)
    pred_h = pred_boxes[:, 3].clamp(min=1e-4)
    tgt_w = target_boxes[:, 2].clamp(min=1e-4)
    tgt_h = target_boxes[:, 3].clamp(min=1e-4)

    size_loss = (pred_w - tgt_w).abs() + (pred_h - tgt_h).abs()

    pred_ratio = torch.log(pred_w / pred_h)
    tgt_ratio = torch.log(tgt_w / tgt_h)
    aspect_loss = (pred_ratio - tgt_ratio).abs()

    total = safe_nan_to_num(size_loss + aspect_weight * aspect_loss, nan=0.0, posinf=10.0, neginf=10.0)

    if valid_mask.ndim == 2:
        valid_mask = valid_mask.view(-1)
    valid_mask = valid_mask.float()
    denom = valid_mask.sum().clamp_min(1.0)
    return (total * valid_mask).sum() / denom


def temporal_box_smooth_loss(
    prev_box: torch.Tensor,
    curr_box: torch.Tensor,
    valid_mask: torch.Tensor,
    center_weight: float = 1.0,
    size_weight: float = 0.5,
) -> torch.Tensor:
    prev_box = sanitize_cxcywh_unit(prev_box)
    curr_box = sanitize_cxcywh_unit(curr_box)

    if valid_mask.ndim == 2:
        valid_mask = valid_mask.view(-1)
    valid_mask = valid_mask.float()

    center_loss = (curr_box[:, 0:2] - prev_box[:, 0:2]).abs().mean(dim=-1)
    size_loss = (curr_box[:, 2:4] - prev_box[:, 2:4]).abs().mean(dim=-1)
    total = safe_nan_to_num(center_weight * center_loss + size_weight * size_loss, nan=0.0, posinf=10.0, neginf=10.0)

    denom = valid_mask.sum().clamp_min(1.0)
    return (total * valid_mask).sum() / denom


# =========================================================
# Raw-frame online recrop helpers
# =========================================================

def split_path_batch(path_batch) -> List[List[str]]:
    if isinstance(path_batch, str):
        return [path_batch.split("\n")]
    if isinstance(path_batch, list):
        return [str(x).split("\n") for x in path_batch]
    raise TypeError(f"Unsupported path batch type: {type(path_batch)}")


def image_box_to_crop_xyxy(
    box_xywh_img: np.ndarray,
    crop_info: Dict[str, float],
) -> np.ndarray:
    x, y, w, h = box_xywh_img.astype(np.float32)

    crop_x1 = float(crop_info["crop_x1"])
    crop_y1 = float(crop_info["crop_y1"])
    crop_size = float(crop_info["crop_size"])
    output_size = float(crop_info["output_size"])

    scale = output_size / max(crop_size, 1e-6)

    x1 = (x - crop_x1) * scale
    y1 = (y - crop_y1) * scale
    x2 = (x + w - crop_x1) * scale
    y2 = (y + h - crop_y1) * scale

    return np.array([x1, y1, x2, y2], dtype=np.float32)


def image_box_to_crop_norm_cxcywh(
    box_xywh_img: np.ndarray,
    crop_info: Dict[str, float],
) -> np.ndarray:
    xyxy = image_box_to_crop_xyxy(box_xywh_img, crop_info)
    size = int(crop_info["output_size"])

    x1, y1, x2, y2 = xyxy
    x1 = np.clip(x1, 0.0, size - 1.0)
    y1 = np.clip(y1, 0.0, size - 1.0)
    x2 = np.clip(x2, 0.0, size - 1.0)
    y2 = np.clip(y2, 0.0, size - 1.0)

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    cx = (x1 + x2) * 0.5 / float(size)
    cy = (y1 + y2) * 0.5 / float(size)
    w = max((x2 - x1) / float(size), 5e-2)
    h = max((y2 - y1) / float(size), 5e-2)
    return np.array([cx, cy, w, h], dtype=np.float32)


def crop_norm_cxcywh_to_image_xywh(
    box_norm_cxcywh: np.ndarray,
    crop_info: Dict[str, float],
) -> np.ndarray:
    cx_n, cy_n, w_n, h_n = box_norm_cxcywh.astype(np.float32)

    cx_n = np.nan_to_num(cx_n, nan=0.5, posinf=1.0, neginf=0.0)
    cy_n = np.nan_to_num(cy_n, nan=0.5, posinf=1.0, neginf=0.0)
    w_n = np.clip(np.nan_to_num(w_n, nan=0.2, posinf=1.0, neginf=0.05), 0.05, 1.0)
    h_n = np.clip(np.nan_to_num(h_n, nan=0.2, posinf=1.0, neginf=0.05), 0.05, 1.0)

    crop_x1 = float(crop_info["crop_x1"])
    crop_y1 = float(crop_info["crop_y1"])
    crop_size = float(crop_info["crop_size"])
    orig_w = float(crop_info["orig_w"])
    orig_h = float(crop_info["orig_h"])

    cx = crop_x1 + cx_n * crop_size
    cy = crop_y1 + cy_n * crop_size
    w = w_n * crop_size
    h = h_n * crop_size

    x = cx - 0.5 * w
    y = cy - 0.5 * h

    x = np.clip(x, 0.0, max(0.0, orig_w - 1.0))
    y = np.clip(y, 0.0, max(0.0, orig_h - 1.0))
    w = np.clip(w, 2.0, max(2.0, orig_w - x))
    h = np.clip(h, 2.0, max(2.0, orig_h - y))

    if x + w > orig_w:
        x = max(0.0, orig_w - w)
    if y + h > orig_h:
        y = max(0.0, orig_h - h)

    return np.array([x, y, w, h], dtype=np.float32)


def pil_to_model_tensor(
    img: Image.Image,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    device: torch.device,
) -> torch.Tensor:
    arr = np.array(ensure_pil_rgb(img), dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    x = torch.from_numpy(arr)
    mean_t = torch.tensor(mean, dtype=x.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(3, 1, 1)
    x = (x - mean_t) / std_t
    return x.to(device)


def detach_state_list(h_prev_list):
    if h_prev_list is None:
        return None
    out = []
    for h in h_prev_list:
        if torch.is_tensor(h):
            out.append(h.detach().clone())
        else:
            out.append(h)
    return out


# =========================================================
# Training phase helpers
# =========================================================

def get_training_phase(cfg, epoch: int) -> str:
    tgsn_only_epochs = int(getattr(cfg.train, "tgsn_only_epochs", 5))
    return "tgsn_only" if epoch <= tgsn_only_epochs else "full"


def get_teacher_force_prob(cfg, epoch: int, phase: str) -> float:
    if phase == "tgsn_only":
        return 1.0

    if not bool(getattr(cfg.train, "use_teacher_force_schedule", True)):
        return float(getattr(cfg.train, "teacher_force_prob", 0.2))

    p_start = float(getattr(cfg.train, "teacher_force_prob_start", 0.25))
    p_mid = float(getattr(cfg.train, "teacher_force_prob_mid", 0.10))
    p_end = float(getattr(cfg.train, "teacher_force_prob_end", 0.02))
    e_mid = int(getattr(cfg.train, "teacher_force_mid_epoch", 10))
    e_end = int(getattr(cfg.train, "teacher_force_end_epoch", 25))

    if epoch <= e_mid:
        r = (epoch - 1) / max(e_mid - 1, 1)
        return p_start + r * (p_mid - p_start)
    if epoch <= e_end:
        r = (epoch - e_mid) / max(e_end - e_mid, 1)
        return p_mid + r * (p_end - p_mid)
    return p_end


def init_template_memory(
    template: torch.Tensor,
    template_bbox: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if template.dim() == 4:
        template = template.unsqueeze(1)
    B, K = template.shape[0], template.shape[1]
    bbox_mem = template_bbox.unsqueeze(1).repeat(1, K, 1)
    return template, bbox_mem


def conservative_template_update(
    template_memory: torch.Tensor,
    template_bbox_memory: torch.Tensor,
    candidate_template: Optional[torch.Tensor],
    candidate_bbox: Optional[torch.Tensor],
    accept_mask: torch.Tensor,
    keep_initial_template: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if candidate_template is None or candidate_bbox is None:
        return template_memory, template_bbox_memory

    B, K = template_memory.shape[:2]
    accept_mask_img = accept_mask.view(B, 1, 1, 1, 1).bool()
    accept_mask_box = accept_mask.view(B, 1, 1).bool()

    if K <= 1:
        new_mem = torch.where(accept_mask_img, candidate_template.unsqueeze(1), template_memory)
        new_bbox = torch.where(accept_mask_box, candidate_bbox.unsqueeze(1), template_bbox_memory)
        return new_mem, new_bbox

    if keep_initial_template and K >= 2:
        shifted_mem = torch.cat(
            [template_memory[:, :1], template_memory[:, 2:], candidate_template.unsqueeze(1)],
            dim=1,
        )
        shifted_bbox = torch.cat(
            [template_bbox_memory[:, :1], template_bbox_memory[:, 2:], candidate_bbox.unsqueeze(1)],
            dim=1,
        )
    else:
        shifted_mem = torch.cat(
            [template_memory[:, 1:], candidate_template.unsqueeze(1)],
            dim=1,
        )
        shifted_bbox = torch.cat(
            [template_bbox_memory[:, 1:], candidate_bbox.unsqueeze(1)],
            dim=1,
        )

    new_mem = torch.where(accept_mask_img, shifted_mem, template_memory)
    new_bbox = torch.where(accept_mask_box, shifted_bbox, template_bbox_memory)
    return new_mem, new_bbox


# =========================================================
# TGSN-only loss
# =========================================================

def compute_tgsn_losses_from_aux(
    tgsn_aux: Optional[Dict[str, Any]],
    cfg,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    zero = torch.zeros((), device=device)

    if tgsn_aux is None:
        return zero, {
            "loss_tgsn_gate": 0.0,
            "loss_tgsn_sep": 0.0,
            "gate_target_mean": 0.0,
            "gate_bg_mean": 0.0,
            "gate_separation": 0.0,
            "sim_target_mean": 0.0,
            "sim_bg_mean": 0.0,
            "sim_separation": 0.0,
        }

    gate_logits = tgsn_aux.get("gate_logits", None)
    gate = tgsn_aux.get("gate", None)
    search_token_mask = tgsn_aux.get("search_token_mask", None)
    similarity = tgsn_aux.get("similarity", None)

    if gate_logits is None or gate is None or search_token_mask is None:
        return zero, {
            "loss_tgsn_gate": 0.0,
            "loss_tgsn_sep": 0.0,
            "gate_target_mean": 0.0,
            "gate_bg_mean": 0.0,
            "gate_separation": 0.0,
            "sim_target_mean": 0.0,
            "sim_bg_mean": 0.0,
            "sim_separation": 0.0,
        }

    gate_logits = safe_nan_to_num(gate_logits.float(), nan=0.0, posinf=20.0, neginf=-20.0)
    gate = safe_nan_to_num(gate.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    target_mask = safe_nan_to_num(search_token_mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

    if target_mask.ndim == 2:
        target_mask = target_mask.unsqueeze(-1)

    bg_mask = 1.0 - target_mask

    pos_weight = torch.tensor(
        [float(getattr(cfg.loss, "tgsn_pos_weight", 2.0))],
        dtype=gate_logits.dtype,
        device=gate_logits.device,
    )

    gate_bce = F.binary_cross_entropy_with_logits(
        gate_logits,
        target_mask,
        pos_weight=pos_weight,
        reduction="mean",
    )
    gate_bce = gate_bce * float(getattr(cfg.loss, "tgsn_gate_boost", 5.0))

    num_pos = target_mask.sum().clamp_min(1.0)
    num_neg = bg_mask.sum().clamp_min(1.0)

    gate_target_mean = (gate * target_mask).sum() / num_pos
    gate_bg_mean = (gate * bg_mask).sum() / num_neg
    gate_sep = gate_target_mean - gate_bg_mean
    loss_sep = -gate_sep

    if similarity is not None:
        similarity = safe_nan_to_num(similarity.float(), nan=0.0, posinf=10.0, neginf=-10.0)
        sim_target_mean = (similarity * target_mask).sum() / num_pos
        sim_bg_mean = (similarity * bg_mask).sum() / num_neg
        sim_sep = sim_target_mean - sim_bg_mean
    else:
        sim_target_mean = zero
        sim_bg_mean = zero
        sim_sep = zero

    total_tgsn = (
        float(getattr(cfg.loss, "tgsn_gate_weight", 1.0)) * gate_bce
        + float(getattr(cfg.loss, "tgsn_sep_weight", 5.0)) * loss_sep
    )
    total_tgsn = safe_nan_to_num(total_tgsn, nan=0.0, posinf=10.0, neginf=10.0)

    stats = {
        "loss_tgsn_gate": float(gate_bce.detach().item()),
        "loss_tgsn_sep": float(loss_sep.detach().item()),
        "gate_target_mean": float(gate_target_mean.detach().item()),
        "gate_bg_mean": float(gate_bg_mean.detach().item()),
        "gate_separation": float(gate_sep.detach().item()),
        "sim_target_mean": float(sim_target_mean.detach().item()),
        "sim_bg_mean": float(sim_bg_mean.detach().item()),
        "sim_separation": float(sim_sep.detach().item()),
    }
    return total_tgsn, stats


# =========================================================
# Scheduler / history / checkpoint
# =========================================================

class WarmupCosineScheduler:
    def __init__(self, optimizer, base_lr, min_lr, total_epochs, warmup_epochs=5):
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(max(0, warmup_epochs))
        self.last_epoch = 0

    def step(self):
        self.last_epoch += 1
        lr = self.get_lr(self.last_epoch)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_lr(self, epoch: int) -> float:
        if self.warmup_epochs > 0 and epoch <= self.warmup_epochs:
            return self.base_lr * (epoch / float(self.warmup_epochs))

        if self.total_epochs <= self.warmup_epochs:
            return self.min_lr

        progress = (epoch - self.warmup_epochs) / float(self.total_epochs - self.warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def state_dict(self):
        return {
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "total_epochs": self.total_epochs,
            "warmup_epochs": self.warmup_epochs,
            "last_epoch": self.last_epoch,
        }

    def load_state_dict(self, state_dict):
        self.base_lr = state_dict["base_lr"]
        self.min_lr = state_dict["min_lr"]
        self.total_epochs = state_dict["total_epochs"]
        self.warmup_epochs = state_dict["warmup_epochs"]
        self.last_epoch = state_dict["last_epoch"]
        lr = self.get_lr(self.last_epoch)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr


def init_empty_history() -> Dict[str, List[float]]:
    return {
        "train_loss": [],
        "train_iou": [],
        "train_score": [],
        "train_score_tgt": [],
        "train_loss_tgsn_gate": [],
        "train_loss_tgsn_sep": [],
        "train_gate_target_mean": [],
        "train_gate_bg_mean": [],
        "train_gate_separation": [],
        "train_sim_target_mean": [],
        "train_sim_bg_mean": [],
        "train_sim_separation": [],
        "val_loss": [],
        "val_iou": [],
        "val_score": [],
        "val_score_tgt": [],
        "val_loss_tgsn_gate": [],
        "val_loss_tgsn_sep": [],
        "val_gate_target_mean": [],
        "val_gate_bg_mean": [],
        "val_gate_separation": [],
        "val_sim_target_mean": [],
        "val_sim_bg_mean": [],
        "val_sim_separation": [],
        "lr": [],
    }


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    epoch: int,
    history: Dict[str, List[float]],
    save_path: str,
) -> None:
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "history": history,
    }
    torch.save(state, save_path)


# =========================================================
# Freeze / unfreeze
# =========================================================

def set_requires_grad(module: Optional[torch.nn.Module], flag: bool) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = flag


def set_trainable_state_for_epoch(model, cfg, epoch: int) -> str:
    phase = get_training_phase(cfg, epoch)

    # always train patch embed + TGSN in both phases
    set_requires_grad(getattr(model, "patch_embed", None), True)
    set_requires_grad(getattr(model, "tgsn", None), True)

    if phase == "tgsn_only":
        set_requires_grad(getattr(model, "backbone", None), False)
        set_requires_grad(getattr(model, "sa_assm", None), False)
        set_requires_grad(getattr(model, "air", None), False)
        set_requires_grad(getattr(model, "box_head", None), False)
        return "tgsn_only"

    set_requires_grad(getattr(model, "backbone", None), True)
    set_requires_grad(getattr(model, "sa_assm", None), bool(getattr(cfg.model, "use_sa_assm", False)))
    set_requires_grad(getattr(model, "air", None), bool(getattr(cfg.model, "use_air", False)))
    set_requires_grad(getattr(model, "box_head", None), True)
    return "full_train"


def count_trainable_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = 0
    trainable = 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total


# =========================================================
# Batch parsing
# =========================================================

def parse_sequence_batch(batch: Dict[str, torch.Tensor]):
    template = batch["template"].float()
    target_score = batch["target_score"].float()
    valid_seq = batch["valid_seq"].float()

    template_bbox = batch["template_bbox"].float()
    search_gt_bbox_xywh_img_seq = batch["search_gt_bbox_xywh_img_seq"].float()
    search_image_size_seq = batch["search_image_size_seq"].float()
    template_gt_bbox_xywh_img_seq = batch["template_gt_bbox_xywh_img_seq"].float()

    search_image_paths = split_path_batch(batch["search_image_paths_str"])

    return {
        "template": template,
        "target_score": target_score,
        "valid_seq": valid_seq,
        "template_bbox": template_bbox,
        "search_gt_bbox_xywh_img_seq": search_gt_bbox_xywh_img_seq,
        "search_image_size_seq": search_image_size_seq,
        "template_gt_bbox_xywh_img_seq": template_gt_bbox_xywh_img_seq,
        "search_image_paths": search_image_paths,
    }


# =========================================================
# Core rollout
# =========================================================

def run_sequence_rollout(
    model,
    criterion,
    batch,
    device,
    cfg,
    epoch: int,
    is_train: bool,
):
    phase = get_training_phase(cfg, epoch)

    data = parse_sequence_batch(batch)

    template = data["template"].to(device, non_blocking=True)
    target_score = data["target_score"].to(device, non_blocking=True)
    valid_seq = data["valid_seq"].to(device, non_blocking=True)

    template_bbox = data["template_bbox"].to(device, non_blocking=True)
    search_gt_bbox_xywh_img_seq = data["search_gt_bbox_xywh_img_seq"].to(device, non_blocking=True)
    search_image_size_seq = data["search_image_size_seq"].to(device, non_blocking=True)
    search_image_paths = data["search_image_paths"]

    B = template.shape[0]
    T = search_gt_bbox_xywh_img_seq.shape[1]

    if valid_seq.dim() == 3 and valid_seq.size(-1) == 1:
        valid_seq = valid_seq.squeeze(-1)

    template_memory, template_bbox_memory = init_template_memory(template, template_bbox)
    h_prev_list = None
    prev_pred_img_box = data["template_gt_bbox_xywh_img_seq"][:, -1].to(device, non_blocking=True).clone()

    teacher_force_prob = get_teacher_force_prob(cfg, epoch, phase)

    use_template_update = bool(getattr(cfg.train, "use_template_update_training", True))
    template_update_interval = int(getattr(cfg.train, "train_template_update_interval", 5))
    template_update_score_thr = float(getattr(cfg.train, "train_template_update_score_threshold", 0.45))
    template_update_start_epoch = max(int(getattr(cfg.train, "template_update_warmup_epoch", 6)), int(getattr(cfg.train, "tgsn_only_epochs", 5)) + 1)

    search_factor = float(getattr(cfg.data, "search_factor", 4.0))
    template_factor = float(getattr(cfg.data, "template_factor", 2.0))

    rollout_alpha = float(getattr(cfg.train, "rollout_box_blend_alpha", 0.30))
    rollout_center_shift = float(getattr(cfg.train, "rollout_max_center_shift", 0.12))
    rollout_min_scale = float(getattr(cfg.train, "rollout_min_scale", 0.85))
    rollout_max_scale = float(getattr(cfg.train, "rollout_max_scale", 1.20))

    size_loss_weight = float(getattr(cfg.train, "size_loss_weight", 1.0))
    aspect_loss_weight = float(getattr(cfg.train, "aspect_loss_weight", 0.5))
    temporal_box_smooth_weight = float(getattr(cfg.train, "temporal_box_smooth_weight", 0.2))

    temporal_weights = getattr(cfg.train, "temporal_loss_weights", None)
    if temporal_weights is None or len(temporal_weights) < T:
        temporal_weights = [1.0 / float(T) for _ in range(T)]
    else:
        temporal_weights = list(temporal_weights[:T])

    loss_total = template.new_zeros(())
    norm_w = 0.0

    stats_accum = {
        "loss": 0.0,
        "iou": 0.0,
        "score": 0.0,
        "score_tgt": 0.0,
        "loss_tgsn_gate": 0.0,
        "loss_tgsn_sep": 0.0,
        "gate_target_mean": 0.0,
        "gate_bg_mean": 0.0,
        "gate_separation": 0.0,
        "sim_target_mean": 0.0,
        "sim_bg_mean": 0.0,
        "sim_separation": 0.0,
        "skip_batch": False,
        "skip_reason": "",
        "phase": phase,
    }

    last_outputs = None
    last_search_tensor = None
    last_gt_crop_box = None

    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)

    for t in range(T):
        gt_box_img_t = search_gt_bbox_xywh_img_seq[:, t]
        img_size_t = search_image_size_seq[:, t]
        valid_t = valid_seq[:, t]

        if phase == "tgsn_only":
            driver_img_box = gt_box_img_t.detach()
        else:
            if is_train:
                if torch.rand(1).item() < teacher_force_prob:
                    driver_img_box = gt_box_img_t.detach()
                else:
                    driver_img_box = 0.7 * prev_pred_img_box.detach() + 0.3 * gt_box_img_t.detach()
            else:
                driver_img_box = prev_pred_img_box.detach()

        driver_img_box = sanitize_xywh_img(driver_img_box, img_size_t)

        search_tensors = []
        gt_crop_boxes = []
        crop_infos = []

        for b in range(B):
            raw_path = search_image_paths[b][t]
            raw_img = open_image_rgb(raw_path)

            driver_np = driver_img_box[b].detach().cpu().numpy().astype(np.float32)
            driver_np = clip_box_xywh(driver_np, raw_img.size[0], raw_img.size[1])

            crop_img, _, crop_info = sample_target(
                raw_img,
                driver_np,
                search_area_factor=search_factor,
                output_size=cfg.model.search_size,
            )

            gt_np = gt_box_img_t[b].detach().cpu().numpy().astype(np.float32)
            gt_crop_norm = image_box_to_crop_norm_cxcywh(gt_np, crop_info)

            search_tensors.append(pil_to_model_tensor(crop_img, mean, std, device))
            gt_crop_boxes.append(gt_crop_norm)
            crop_infos.append(crop_info)

        search_t = torch.stack(search_tensors, dim=0)
        gt_crop_box_t = torch.tensor(np.stack(gt_crop_boxes, axis=0), dtype=torch.float32, device=device)
        gt_crop_box_t = sanitize_cxcywh_unit(gt_crop_box_t)

        if template_memory.size(1) == 1:
            template_input = template_memory[:, 0]
            template_bbox_input = template_bbox_memory[:, 0]
            template_bbox_seq_input = None
        else:
            template_input = template_memory
            template_bbox_input = template_bbox_memory[:, -1]
            template_bbox_seq_input = template_bbox_memory

        outputs = model(
            template=template_input,
            search=search_t,
            template_bbox=template_bbox_input,
            search_bbox=gt_crop_box_t,
            template_bbox_seq=template_bbox_seq_input,
            h_prev_list=detach_state_list(h_prev_list),
            return_aux=True,
        )

        pred_boxes = sanitize_cxcywh_unit(outputs["pred_boxes"].float())
        pred_scores = safe_nan_to_num(outputs["pred_scores"].float(), nan=0.0, posinf=10.0, neginf=-10.0)

        # TGSN loss is always computed
        tgsn_loss, tgsn_stats = compute_tgsn_losses_from_aux(
            outputs.get("tgsn_aux", None),
            cfg=cfg,
            device=device,
        )

        if phase == "tgsn_only":
            step_loss = tgsn_loss
            pred_for_stats = pred_boxes
            quality_targets = target_score.expand_as(pred_scores).detach()
        else:
            if is_train and torch.rand(1).item() < teacher_force_prob:
                prev_crop_ref = gt_crop_box_t.detach()
            else:
                prev_crop_ref = pred_boxes.detach()

            smoothed_pred_crop = smooth_box_update(
                prev_box=prev_crop_ref,
                pred_box=pred_boxes,
                alpha=rollout_alpha,
                max_center_shift=rollout_center_shift,
                min_scale=rollout_min_scale,
                max_scale=rollout_max_scale,
            )
            smoothed_pred_crop = sanitize_cxcywh_unit(smoothed_pred_crop)

            quality_targets = build_quality_targets(
                pred_boxes=smoothed_pred_crop,
                target_boxes=gt_crop_box_t,
                valid_mask=valid_t,
            )
            quality_targets = torch.maximum(quality_targets, target_score * 0.4)
            quality_targets = safe_nan_to_num(quality_targets, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

            base_loss, _ = criterion(
                pred_boxes=smoothed_pred_crop.float(),
                pred_scores=pred_scores.float(),
                target_boxes=gt_crop_box_t.float(),
                target_scores=quality_targets.float(),
                tgsn_aux=outputs.get("tgsn_aux", None),
                return_aux=True,
            )
            base_loss = safe_nan_to_num(base_loss, nan=0.0, posinf=10.0, neginf=10.0)

            loss_size_aspect = size_aspect_stability_loss(
                pred_boxes=smoothed_pred_crop,
                target_boxes=gt_crop_box_t,
                valid_mask=valid_t,
                aspect_weight=aspect_loss_weight,
            )

            loss_temporal_box = temporal_box_smooth_loss(
                prev_box=pred_boxes.detach(),
                curr_box=smoothed_pred_crop,
                valid_mask=valid_t,
                center_weight=1.0,
                size_weight=0.5,
            )

            step_loss = (
                base_loss
                + size_loss_weight * loss_size_aspect
                + temporal_box_smooth_weight * loss_temporal_box
                + tgsn_loss
            )
            step_loss = safe_nan_to_num(step_loss, nan=0.0, posinf=10.0, neginf=10.0)
            pred_for_stats = smoothed_pred_crop

        # update next image-space box
        pred_img_boxes = []
        for b in range(B):
            pred_crop_np = pred_for_stats[b].detach().cpu().numpy().astype(np.float32)
            pred_img_np = crop_norm_cxcywh_to_image_xywh(pred_crop_np, crop_infos[b])
            pred_img_boxes.append(pred_img_np)
        pred_img_boxes = torch.tensor(np.stack(pred_img_boxes, axis=0), dtype=torch.float32, device=device)
        pred_img_boxes = sanitize_xywh_img(pred_img_boxes, img_size_t)

        if (
            phase == "full"
            and use_template_update
            and epoch >= template_update_start_epoch
            and template_update_interval > 0
            and ((t + 1) % template_update_interval == 0)
        ):
            pred_score_sig = pred_scores.detach().sigmoid().view(-1)
            iou_img = compute_batch_iou_xywh(pred_img_boxes.detach(), gt_box_img_t.detach())
            accept_mask = (
                (pred_score_sig >= template_update_score_thr)
                & (iou_img >= 0.55)
                & (valid_t.view(-1) > 0.5)
            )

            candidate_templates = []
            candidate_template_boxes = []

            for b in range(B):
                raw_path = search_image_paths[b][t]
                raw_img = open_image_rgb(raw_path)

                cand_box_np = pred_img_boxes[b].detach().cpu().numpy().astype(np.float32)
                cand_box_np = clip_box_xywh(cand_box_np, raw_img.size[0], raw_img.size[1])

                tpl_img, tpl_box_xyxy, _ = sample_target(
                    raw_img,
                    cand_box_np,
                    search_area_factor=template_factor,
                    output_size=cfg.model.template_size,
                )

                tpl_tensor = pil_to_model_tensor(tpl_img, mean, std, device)
                tpl_box_xyxy = np.clip(tpl_box_xyxy, 0.0, cfg.model.template_size - 1.0)
                tpl_box_norm = np.array(
                    [
                        ((tpl_box_xyxy[0] + tpl_box_xyxy[2]) * 0.5) / float(cfg.model.template_size),
                        ((tpl_box_xyxy[1] + tpl_box_xyxy[3]) * 0.5) / float(cfg.model.template_size),
                        max((tpl_box_xyxy[2] - tpl_box_xyxy[0]) / float(cfg.model.template_size), 5e-2),
                        max((tpl_box_xyxy[3] - tpl_box_xyxy[1]) / float(cfg.model.template_size), 5e-2),
                    ],
                    dtype=np.float32,
                )

                candidate_templates.append(tpl_tensor)
                candidate_template_boxes.append(tpl_box_norm)

            candidate_templates = torch.stack(candidate_templates, dim=0)
            candidate_template_boxes = torch.tensor(
                np.stack(candidate_template_boxes, axis=0), dtype=torch.float32, device=device
            )

            template_memory, template_bbox_memory = conservative_template_update(
                template_memory=template_memory,
                template_bbox_memory=template_bbox_memory,
                candidate_template=candidate_templates,
                candidate_bbox=candidate_template_boxes,
                accept_mask=accept_mask,
                keep_initial_template=bool(getattr(cfg.train, "keep_initial_template", True)),
            )

        w_t = float(temporal_weights[t])
        loss_total = loss_total + w_t * step_loss
        norm_w += w_t

        with torch.no_grad():
            iou_t = compute_batch_iou(pred_for_stats.detach(), gt_crop_box_t.detach()).mean()
            score_t = pred_scores.detach().sigmoid().mean()
            score_tgt_t = quality_targets.detach().mean()

            stats_accum["loss"] += w_t * float(step_loss.item())
            stats_accum["iou"] += w_t * float(iou_t.item())
            stats_accum["score"] += w_t * float(score_t.item())
            stats_accum["score_tgt"] += w_t * float(score_tgt_t.item())
            stats_accum["loss_tgsn_gate"] += w_t * float(tgsn_stats["loss_tgsn_gate"])
            stats_accum["loss_tgsn_sep"] += w_t * float(tgsn_stats["loss_tgsn_sep"])
            stats_accum["gate_target_mean"] += w_t * float(tgsn_stats["gate_target_mean"])
            stats_accum["gate_bg_mean"] += w_t * float(tgsn_stats["gate_bg_mean"])
            stats_accum["gate_separation"] += w_t * float(tgsn_stats["gate_separation"])
            stats_accum["sim_target_mean"] += w_t * float(tgsn_stats["sim_target_mean"])
            stats_accum["sim_bg_mean"] += w_t * float(tgsn_stats["sim_bg_mean"])
            stats_accum["sim_separation"] += w_t * float(tgsn_stats["sim_separation"])

        prev_pred_img_box = pred_img_boxes.detach().clone()
        h_prev_list = detach_state_list(outputs.get("h_next_list", None))

        last_outputs = outputs
        last_search_tensor = search_t
        last_gt_crop_box = gt_crop_box_t

    loss_total = loss_total / max(norm_w, 1e-6)
    loss_total = safe_nan_to_num(loss_total, nan=0.0, posinf=10.0, neginf=10.0)

    for k in [
        "loss",
        "iou",
        "score",
        "score_tgt",
        "loss_tgsn_gate",
        "loss_tgsn_sep",
        "gate_target_mean",
        "gate_bg_mean",
        "gate_separation",
        "sim_target_mean",
        "sim_bg_mean",
        "sim_separation",
    ]:
        stats_accum[k] /= max(norm_w, 1e-6)

    return loss_total, stats_accum, last_outputs, last_search_tensor, last_gt_crop_box


# =========================================================
# Train / val
# =========================================================

def train_one_epoch(
    model,
    criterion,
    optimizer,
    scaler,
    loader,
    device,
    cfg,
    epoch: int,
    total_epochs: int,
    preview_dir: str,
):
    model.train()
    phase = get_training_phase(cfg, epoch)

    loss_meter = AverageMeter("loss")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_tgt_meter = AverageMeter("score_tgt")
    loss_tgsn_gate_meter = AverageMeter("loss_tgsn_gate")
    loss_tgsn_sep_meter = AverageMeter("loss_tgsn_sep")
    gate_target_meter = AverageMeter("gate_target_mean")
    gate_bg_meter = AverageMeter("gate_bg_mean")
    gate_sep_meter = AverageMeter("gate_separation")
    sim_target_meter = AverageMeter("sim_target_mean")
    sim_bg_meter = AverageMeter("sim_bg_mean")
    sim_sep_meter = AverageMeter("sim_separation")

    num_batches = len(loader)
    start_time = time.time()

    for batch_idx, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)

        # AMP off by default for stability
        with torch.amp.autocast("cuda", enabled=(cfg.train.amp and device.type == "cuda")):
            loss, stats, outputs, search_tensor, target_boxes = run_sequence_rollout(
                model=model,
                criterion=criterion,
                batch=batch,
                device=device,
                cfg=cfg,
                epoch=epoch,
                is_train=True,
            )

        if (loss is None) or bool(stats.get("skip_batch", False)):
            print(
                f"[Warning] Skip train batch epoch={epoch}, batch={batch_idx} | "
                f"reason={stats.get('skip_reason', 'unknown')}"
            )
            optimizer.zero_grad(set_to_none=True)
            continue

        if not torch.isfinite(loss):
            print(f"[Warning] Non-finite loss at epoch={epoch}, batch={batch_idx}. Skip.")
            optimizer.zero_grad(set_to_none=True)
            continue

        if cfg.train.amp and device.type == "cuda":
            scaler.scale(loss).backward()
            if getattr(cfg.train, "clip_grad", None) is not None and cfg.train.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if getattr(cfg.train, "clip_grad", None) is not None and cfg.train.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            optimizer.step()

        loss_meter.update(stats["loss"], 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_tgt_meter.update(stats["score_tgt"], 1)
        loss_tgsn_gate_meter.update(stats["loss_tgsn_gate"], 1)
        loss_tgsn_sep_meter.update(stats["loss_tgsn_sep"], 1)
        gate_target_meter.update(stats["gate_target_mean"], 1)
        gate_bg_meter.update(stats["gate_bg_mean"], 1)
        gate_sep_meter.update(stats["gate_separation"], 1)
        sim_target_meter.update(stats["sim_target_mean"], 1)
        sim_bg_meter.update(stats["sim_bg_mean"], 1)
        sim_sep_meter.update(stats["sim_separation"], 1)

        eta = compute_eta(start_time, batch_idx, num_batches)
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"[Train][{phase}] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_tgt_meter.avg:.4f} | "
            f"TGSNGate {loss_tgsn_gate_meter.avg:.4f} | "
            f"TGSNSep {loss_tgsn_sep_meter.avg:.4f} | "
            f"GateTgt {gate_target_meter.avg:.4f} | "
            f"GateBg {gate_bg_meter.avg:.4f} | "
            f"GateSep {gate_sep_meter.avg:.4f} | "
            f"SimTgt {sim_target_meter.avg:.4f} | "
            f"SimBg {sim_bg_meter.avg:.4f} | "
            f"SimSep {sim_sep_meter.avg:.4f} | "
            f"LR {lr_now:.6e} | ETA {eta}"
        )

        if batch_idx == 1 and outputs is not None:
            ensure_dir(preview_dir)

            vis_metrics = {
                "epoch": int(epoch),
                "mode": "train",
                "phase": phase,
                "loss": float(stats["loss"]),
                "iou": float(stats["iou"]),
                "score_raw": float(stats["score"]),
                "score_tgt": float(stats["score_tgt"]),
                "tgsn_gate_loss": float(stats["loss_tgsn_gate"]),
                "tgsn_sep_loss": float(stats["loss_tgsn_sep"]),
                "gate_target_mean": float(stats["gate_target_mean"]),
                "gate_bg_mean": float(stats["gate_bg_mean"]),
                "gate_sep": float(stats["gate_separation"]),
                "sim_target_mean": float(stats["sim_target_mean"]),
                "sim_bg_mean": float(stats["sim_bg_mean"]),
                "sim_sep": float(stats["sim_separation"]),
                "lr": float(lr_now),
            }

            save_path = os.path.join(preview_dir, f"train_epoch_{epoch:03d}.jpg")
            title = f"Train Epoch {epoch:03d} [{phase}]"
            draw_boxes_on_search_image(
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                pred_box_norm=sanitize_cxcywh_unit(outputs["pred_boxes"].detach().cpu())[0],
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
                metrics=vis_metrics,
            )

            probe_dir = os.path.join(preview_dir, f"train_tgsn_probe_epoch_{epoch:03d}")
            save_tgsn_probe_visualization(
                outputs=outputs,
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                cfg=cfg,
                save_dir=probe_dir,
                prefix=f"train_e{epoch:03d}",
                extra_metrics=vis_metrics,
            )

    return {
        "loss": loss_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "score_tgt": score_tgt_meter.avg,
        "loss_tgsn_gate": loss_tgsn_gate_meter.avg,
        "loss_tgsn_sep": loss_tgsn_sep_meter.avg,
        "gate_target_mean": gate_target_meter.avg,
        "gate_bg_mean": gate_bg_meter.avg,
        "gate_separation": gate_sep_meter.avg,
        "sim_target_mean": sim_target_meter.avg,
        "sim_bg_mean": sim_bg_meter.avg,
        "sim_separation": sim_sep_meter.avg,
        "phase": phase,
    }


@torch.no_grad()
def validate_one_epoch(
    model,
    criterion,
    loader,
    device,
    cfg,
    epoch: int,
    total_epochs: int,
    preview_dir: str,
):
    model.eval()
    phase = get_training_phase(cfg, epoch)

    loss_meter = AverageMeter("loss")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_tgt_meter = AverageMeter("score_tgt")
    loss_tgsn_gate_meter = AverageMeter("loss_tgsn_gate")
    loss_tgsn_sep_meter = AverageMeter("loss_tgsn_sep")
    gate_target_meter = AverageMeter("gate_target_mean")
    gate_bg_meter = AverageMeter("gate_bg_mean")
    gate_sep_meter = AverageMeter("gate_separation")
    sim_target_meter = AverageMeter("sim_target_mean")
    sim_bg_meter = AverageMeter("sim_bg_mean")
    sim_sep_meter = AverageMeter("sim_separation")

    num_batches = len(loader)
    start_time = time.time()

    for batch_idx, batch in enumerate(loader, start=1):
        loss, stats, outputs, search_tensor, target_boxes = run_sequence_rollout(
            model=model,
            criterion=criterion,
            batch=batch,
            device=device,
            cfg=cfg,
            epoch=epoch,
            is_train=False,
        )

        if (loss is None) or bool(stats.get("skip_batch", False)):
            print(
                f"[Warning] Skip val batch epoch={epoch}, batch={batch_idx} | "
                f"reason={stats.get('skip_reason', 'unknown')}"
            )
            continue

        if not torch.isfinite(loss):
            continue

        loss_meter.update(stats["loss"], 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_tgt_meter.update(stats["score_tgt"], 1)
        loss_tgsn_gate_meter.update(stats["loss_tgsn_gate"], 1)
        loss_tgsn_sep_meter.update(stats["loss_tgsn_sep"], 1)
        gate_target_meter.update(stats["gate_target_mean"], 1)
        gate_bg_meter.update(stats["gate_bg_mean"], 1)
        gate_sep_meter.update(stats["gate_separation"], 1)
        sim_target_meter.update(stats["sim_target_mean"], 1)
        sim_bg_meter.update(stats["sim_bg_mean"], 1)
        sim_sep_meter.update(stats["sim_separation"], 1)

        eta = compute_eta(start_time, batch_idx, num_batches)

        print(
            f"[Valid][{phase}] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_tgt_meter.avg:.4f} | "
            f"TGSNGate {loss_tgsn_gate_meter.avg:.4f} | "
            f"TGSNSep {loss_tgsn_sep_meter.avg:.4f} | "
            f"GateTgt {gate_target_meter.avg:.4f} | "
            f"GateBg {gate_bg_meter.avg:.4f} | "
            f"GateSep {gate_sep_meter.avg:.4f} | "
            f"SimTgt {sim_target_meter.avg:.4f} | "
            f"SimBg {sim_bg_meter.avg:.4f} | "
            f"SimSep {sim_sep_meter.avg:.4f} | "
            f"ETA {eta}"
        )

        if batch_idx == 1 and outputs is not None:
            ensure_dir(preview_dir)

            vis_metrics = {
                "epoch": int(epoch),
                "mode": "val",
                "phase": phase,
                "loss": float(stats["loss"]),
                "iou": float(stats["iou"]),
                "score_raw": float(stats["score"]),
                "score_tgt": float(stats["score_tgt"]),
                "tgsn_gate_loss": float(stats["loss_tgsn_gate"]),
                "tgsn_sep_loss": float(stats["loss_tgsn_sep"]),
                "gate_target_mean": float(stats["gate_target_mean"]),
                "gate_bg_mean": float(stats["gate_bg_mean"]),
                "gate_sep": float(stats["gate_separation"]),
                "sim_target_mean": float(stats["sim_target_mean"]),
                "sim_bg_mean": float(stats["sim_bg_mean"]),
                "sim_sep": float(stats["sim_separation"]),
            }

            save_path = os.path.join(preview_dir, f"val_epoch_{epoch:03d}.jpg")
            title = f"Val Epoch {epoch:03d} [{phase}]"
            draw_boxes_on_search_image(
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                pred_box_norm=sanitize_cxcywh_unit(outputs["pred_boxes"].detach().cpu())[0],
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
                metrics=vis_metrics,
            )

            probe_dir = os.path.join(preview_dir, f"val_tgsn_probe_epoch_{epoch:03d}")
            save_tgsn_probe_visualization(
                outputs=outputs,
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                cfg=cfg,
                save_dir=probe_dir,
                prefix=f"val_e{epoch:03d}",
                extra_metrics=vis_metrics,
            )

    return {
        "loss": loss_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "score_tgt": score_tgt_meter.avg,
        "loss_tgsn_gate": loss_tgsn_gate_meter.avg,
        "loss_tgsn_sep": loss_tgsn_sep_meter.avg,
        "gate_target_mean": gate_target_meter.avg,
        "gate_bg_mean": gate_bg_meter.avg,
        "gate_separation": gate_sep_meter.avg,
        "sim_target_mean": sim_target_meter.avg,
        "sim_bg_mean": sim_bg_meter.avg,
        "sim_separation": sim_sep_meter.avg,
        "phase": phase,
    }


# =========================================================
# Main
# =========================================================

def main():
    cfg = get_config()

    # model switches
    cfg.model.use_tgsn = True
    cfg.model.use_sa_assm = False
    cfg.model.use_air = False
    cfg.model.use_tgsn_anchor = True

    # training schedule
    cfg.train.tgsn_only_epochs = int(getattr(cfg.train, "tgsn_only_epochs", 5))
    cfg.train.tgsn_warmup_epochs = int(getattr(cfg.train, "tgsn_warmup_epochs", 3))

    # stability / learning
    cfg.train.lr = min(float(getattr(cfg.train, "lr", 1e-4)), 2e-5)
    cfg.train.amp = False
    cfg.train.clip_grad = float(getattr(cfg.train, "clip_grad", 5.0))

    # TGSN-heavy supervision during phase 1
    cfg.loss.tgsn_gate_weight = max(float(getattr(cfg.loss, "tgsn_gate_weight", 1.0)), 1.0)
    cfg.loss.tgsn_sep_weight = max(float(getattr(cfg.loss, "tgsn_sep_weight", 5.0)), 5.0)
    cfg.loss.tgsn_gate_boost = max(float(getattr(cfg.loss, "tgsn_gate_boost", 5.0)), 5.0)
    cfg.loss.tgsn_pos_weight = max(float(getattr(cfg.loss, "tgsn_pos_weight", 2.0)), 2.0)

    # rollout stability
    cfg.train.rollout_box_blend_alpha = 0.30
    cfg.train.rollout_max_center_shift = 0.12
    cfg.train.rollout_min_scale = 0.85
    cfg.train.rollout_max_scale = 1.20
    cfg.train.size_loss_weight = 1.0
    cfg.train.aspect_loss_weight = 0.5
    cfg.train.temporal_box_smooth_weight = 0.2

    # --------------------------------------------------
    # Stage 1 논문용 규모 설정
    # --------------------------------------------------
    # 디버깅용 min(...) 제거
    cfg.train.batch_size = int(getattr(cfg.train, "batch_size", 4))
    cfg.train.num_workers = int(getattr(cfg.train, "num_workers", 4))
    cfg.train.prefetch_factor = int(getattr(cfg.train, "prefetch_factor", 2))

    # epoch당 충분한 샘플 수 사용
    cfg.data.samples_per_epoch = int(getattr(cfg.data, "samples_per_epoch", 20000))

    cfg.train.print_freq = 1

    set_seed(cfg.train.seed)

    device = get_device()
    print(f"[Device] {device}")

    exp_name = f"{cfg.train.exp_name}_tgsn_only_then_full"
    exp_dir = os.path.join(cfg.train.output_dir, exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    vis_dir = os.path.join(exp_dir, "visualizations")

    ensure_dir(exp_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)

    train_dataset = GOT10KTrackingDataset(
        cfg=cfg,
        split="train",
        transform=build_default_bbox_pair_transform(cfg, "train"),
        normalize=True,
    )
    val_dataset = GOT10KTrackingDataset(
        cfg=cfg,
        split="val",
        transform=None,
        normalize=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        pin_memory=cfg.train.pin_memory,
        drop_last=True,
        persistent_workers=cfg.train.num_workers > 0,
        prefetch_factor=cfg.train.prefetch_factor if cfg.train.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=cfg.train.pin_memory,
        drop_last=False,
        persistent_workers=cfg.train.num_workers > 0,
        prefetch_factor=cfg.train.prefetch_factor if cfg.train.num_workers > 0 else None,
    )

    model = build_smtrack_sair_from_config(cfg).to(device)
    criterion = build_tracking_loss_from_config(cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=(0.9, 0.999),
    )

    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        base_lr=cfg.train.lr,
        min_lr=cfg.train.min_lr,
        total_epochs=cfg.train.epochs,
        warmup_epochs=cfg.train.warmup_epochs,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.train.amp and device.type == "cuda"))
    history = init_empty_history()
    global_start_time = time.time()

    for epoch in range(1, cfg.train.epochs + 1):
        phase = get_training_phase(cfg, epoch)
        cfg.train.current_phase = phase

        print("\n" + "=" * 120)
        print(f"[Epoch {epoch:03d}/{cfg.train.epochs:03d}] START")
        print("=" * 120)

        train_mode_name = set_trainable_state_for_epoch(model, cfg, epoch)
        trainable_params, total_params = count_trainable_parameters(model)
        print(
            f"[Train Mode] {train_mode_name} | "
            f"phase={phase} | "
            f"tgsn_only_epochs={cfg.train.tgsn_only_epochs} | "
            f"trainable={trainable_params:,} / total={total_params:,}"
        )

        epoch_start = time.time()

        train_stats = train_one_epoch(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            loader=train_loader,
            device=device,
            cfg=cfg,
            epoch=epoch,
            total_epochs=cfg.train.epochs,
            preview_dir=vis_dir,
        )

        val_stats = validate_one_epoch(
            model=model,
            criterion=criterion,
            loader=val_loader,
            device=device,
            cfg=cfg,
            epoch=epoch,
            total_epochs=cfg.train.epochs,
            preview_dir=vis_dir,
        )

        scheduler.step()

        epoch_time = time.time() - epoch_start
        total_elapsed = time.time() - global_start_time
        remaining = (total_elapsed / max(epoch, 1)) * (cfg.train.epochs - epoch)

        history["train_loss"].append(train_stats["loss"])
        history["train_iou"].append(train_stats["iou"])
        history["train_score"].append(train_stats["score"])
        history["train_score_tgt"].append(train_stats["score_tgt"])
        history["train_loss_tgsn_gate"].append(train_stats["loss_tgsn_gate"])
        history["train_loss_tgsn_sep"].append(train_stats["loss_tgsn_sep"])
        history["train_gate_target_mean"].append(train_stats["gate_target_mean"])
        history["train_gate_bg_mean"].append(train_stats["gate_bg_mean"])
        history["train_gate_separation"].append(train_stats["gate_separation"])
        history["train_sim_target_mean"].append(train_stats["sim_target_mean"])
        history["train_sim_bg_mean"].append(train_stats["sim_bg_mean"])
        history["train_sim_separation"].append(train_stats["sim_separation"])

        history["val_loss"].append(val_stats["loss"])
        history["val_iou"].append(val_stats["iou"])
        history["val_score"].append(val_stats["score"])
        history["val_score_tgt"].append(val_stats["score_tgt"])
        history["val_loss_tgsn_gate"].append(val_stats["loss_tgsn_gate"])
        history["val_loss_tgsn_sep"].append(val_stats["loss_tgsn_sep"])
        history["val_gate_target_mean"].append(val_stats["gate_target_mean"])
        history["val_gate_bg_mean"].append(val_stats["gate_bg_mean"])
        history["val_gate_separation"].append(val_stats["gate_separation"])
        history["val_sim_target_mean"].append(val_stats["sim_target_mean"])
        history["val_sim_bg_mean"].append(val_stats["sim_bg_mean"])
        history["val_sim_separation"].append(val_stats["sim_separation"])

        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            history=history,
            save_path=os.path.join(ckpt_dir, "latest.pth"),
        )

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            history=history,
            save_path=os.path.join(
                ckpt_dir,
                f"epoch_{epoch:03d}_phase_{phase}_valIoU_{val_stats['iou']:.4f}_valLoss_{val_stats['loss']:.4f}.pth",
            ),
        )

        with open(os.path.join(exp_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print("-" * 120)
        print(
            f"[Epoch {epoch:03d}/{cfg.train.epochs:03d}] "
            f"Phase={phase} | "
            f"Time {format_time(epoch_time)} | "
            f"Total Elapsed {format_time(total_elapsed)} | "
            f"Remaining {format_time(remaining)}"
        )
        print(
            f"[Train] Loss {train_stats['loss']:.4f} | "
            f"IoU {train_stats['iou']:.4f} | "
            f"ScoreRaw {train_stats['score']:.4f} | "
            f"ScoreTgt {train_stats['score_tgt']:.4f} | "
            f"TGSNGate {train_stats['loss_tgsn_gate']:.4f} | "
            f"TGSNSep {train_stats['loss_tgsn_sep']:.4f} | "
            f"GateTgt {train_stats['gate_target_mean']:.4f} | "
            f"GateBg {train_stats['gate_bg_mean']:.4f} | "
            f"GateSep {train_stats['gate_separation']:.4f} | "
            f"SimTgt {train_stats['sim_target_mean']:.4f} | "
            f"SimBg {train_stats['sim_bg_mean']:.4f} | "
            f"SimSep {train_stats['sim_separation']:.4f}"
        )
        print(
            f"[Valid] Loss {val_stats['loss']:.4f} | "
            f"IoU {val_stats['iou']:.4f} | "
            f"ScoreRaw {val_stats['score']:.4f} | "
            f"ScoreTgt {val_stats['score_tgt']:.4f} | "
            f"TGSNGate {val_stats['loss_tgsn_gate']:.4f} | "
            f"TGSNSep {val_stats['loss_tgsn_sep']:.4f} | "
            f"GateTgt {val_stats['gate_target_mean']:.4f} | "
            f"GateBg {val_stats['gate_bg_mean']:.4f} | "
            f"GateSep {val_stats['gate_separation']:.4f} | "
            f"SimTgt {val_stats['sim_target_mean']:.4f} | "
            f"SimBg {val_stats['sim_bg_mean']:.4f} | "
            f"SimSep {val_stats['sim_separation']:.4f}"
        )
        print(f"[LR] {optimizer.param_groups[0]['lr']:.6e}")
        print("-" * 120)

    print("\nTraining completed.")


if __name__ == "__main__":
    main()
 """


# tools/train.py
# stage2
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from configs.default import get_config
from datasets.tracking_dataset import (
    GOT10KTrackingDataset,
    build_default_bbox_pair_transform,
    ensure_pil_rgb,
    sample_target,
    clip_box_xywh,
)
from losses.tracking_loss import build_tracking_loss_from_config
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.bbox_ops import box_cxcywh_to_xyxy, matched_box_iou
from utils.misc import (
    AverageMeter,
    compute_eta,
    ensure_dir,
    format_time,
    get_device,
    set_seed,
)


# =========================================================
# Basic utils
# =========================================================

def open_image_rgb(path: str) -> Image.Image:
    return ensure_pil_rgb(Image.open(path).convert("RGB"))


def denormalize_image_tensor(
    x: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    x = x * std_t + mean_t
    return x.clamp(0.0, 1.0)


def tensor_to_pil_image(x: torch.Tensor) -> Image.Image:
    x = x.detach().cpu().float().clamp(0.0, 1.0)
    x = (x * 255.0).round().byte()
    x = x.permute(1, 2, 0).numpy()
    return Image.fromarray(x, mode="RGB")


# =========================================================
# Visualization helpers
# =========================================================

def format_metrics_lines(metrics: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    for k, v in metrics.items():
        if isinstance(v, float):
            lines.append(f"{k}: {v:.4f}")
        elif isinstance(v, int):
            lines.append(f"{k}: {v}")
        else:
            lines.append(f"{k}: {v}")
    return lines


def save_metrics_text(save_path: str, metrics: Dict[str, Any]) -> None:
    txt_path = os.path.splitext(save_path)[0] + "_metrics.txt"
    json_path = os.path.splitext(save_path)[0] + "_metrics.json"

    with open(txt_path, "w", encoding="utf-8") as f:
        for line in format_metrics_lines(metrics):
            f.write(line + "\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def draw_metrics_panel(
    draw: ImageDraw.ImageDraw,
    metrics: Dict[str, Any],
    x: int = 6,
    y: int = 6,
    line_height: int = 16,
    pad: int = 6,
):
    lines = format_metrics_lines(metrics)
    if len(lines) == 0:
        return

    max_chars = max(len(s) for s in lines)
    panel_w = max(200, max_chars * 8 + pad * 2)
    panel_h = len(lines) * line_height + pad * 2

    draw.rectangle(
        [x, y, x + panel_w, y + panel_h],
        fill=(0, 0, 0),
        outline=(255, 255, 255),
        width=1,
    )

    for i, line in enumerate(lines):
        draw.text((x + pad, y + pad + i * line_height), line, fill=(255, 255, 0))


def draw_boxes_on_search_image(
    search_tensor: torch.Tensor,
    gt_box_norm: torch.Tensor,
    pred_box_norm: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    save_path: str,
    title_text: str = "",
    metrics: Optional[Dict[str, Any]] = None,
) -> None:
    img = denormalize_image_tensor(search_tensor, mean, std)
    img_pil = tensor_to_pil_image(img).convert("RGB")
    draw = ImageDraw.Draw(img_pil)

    size = img_pil.size[0]
    gt_xyxy = (box_cxcywh_to_xyxy(gt_box_norm.unsqueeze(0)).squeeze(0) * size).detach().cpu()
    pred_xyxy = (box_cxcywh_to_xyxy(pred_box_norm.unsqueeze(0)).squeeze(0) * size).detach().cpu()

    draw.rectangle([float(v) for v in gt_xyxy.tolist()], outline=(0, 255, 0), width=3)
    draw.rectangle([float(v) for v in pred_xyxy.tolist()], outline=(255, 0, 0), width=3)

    if title_text:
        draw.rectangle([5, size - 28, min(size - 5, 5 + len(title_text) * 8), size - 5], fill=(0, 0, 0))
        draw.text((8, size - 24), title_text, fill=(255, 255, 255))

    if metrics is not None:
        draw_metrics_panel(draw, metrics, x=6, y=6)
        save_metrics_text(save_path, metrics)

    img_pil.save(save_path)


def normalize_map_tensor(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    x = x - x.min()
    x = x / x.max().clamp(min=1e-6)
    return x


def tensor_hw_to_overlay(
    search_tensor: torch.Tensor,
    heatmap_2d: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    out_size: int,
    alpha: float = 0.45,
) -> np.ndarray:
    search_vis = denormalize_image_tensor(search_tensor, mean, std)
    search_np = search_vis.detach().cpu().permute(1, 2, 0).numpy()

    heat_up = F.interpolate(
        heatmap_2d.unsqueeze(0).unsqueeze(0),
        size=(out_size, out_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    heat_up = normalize_map_tensor(heat_up).detach().cpu().numpy()
    cmap = plt.get_cmap("jet")
    heat_rgb = cmap(heat_up)[..., :3]
    overlay = (1.0 - alpha) * search_np + alpha * heat_rgb
    return np.clip(overlay, 0.0, 1.0)


def save_overlay_with_box(
    np_img: np.ndarray,
    gt_box_norm: torch.Tensor,
    save_path: str,
    title: str,
) -> None:
    pil = Image.fromarray((np_img * 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)

    size = pil.size[0]
    gt_xyxy = (box_cxcywh_to_xyxy(gt_box_norm.unsqueeze(0)).squeeze(0) * size).detach().cpu()
    draw.rectangle([float(v) for v in gt_xyxy.tolist()], outline=(0, 255, 0), width=3)
    draw.text((6, 6), title, fill=(255, 255, 255))
    pil.save(save_path)


@torch.no_grad()
def save_tgsn_probe_visualization(
    outputs: Dict[str, Any],
    search_tensor: torch.Tensor,
    gt_box_norm: torch.Tensor,
    cfg,
    save_dir: str,
    prefix: str,
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_dir(save_dir)

    tgsn_aux = outputs.get("tgsn_aux", None)
    search_grid = outputs.get("search_grid", None)

    if tgsn_aux is None or search_grid is None:
        return

    gh, gw = search_grid
    out_size = search_tensor.shape[-1]

    gate = tgsn_aux.get("gate", None)
    similarity = tgsn_aux.get("similarity", None)
    search_token_mask = tgsn_aux.get("search_token_mask", None)

    if gate is None or similarity is None:
        return

    gate_map = gate[0].squeeze(-1).view(gh, gw)
    sim_map = similarity[0].squeeze(-1).view(gh, gw)

    maps = {
        "gate": normalize_map_tensor(gate_map),
        "similarity": normalize_map_tensor(sim_map),
    }

    if search_token_mask is not None:
        maps["gt_token_mask"] = search_token_mask[0].view(gh, gw).float()

    metrics = {
        "gate_target_mean": float(tgsn_aux.get("gate_target_mean", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("gate_target_mean", None)) else 0.0,
        "gate_bg_mean": float(tgsn_aux.get("gate_bg_mean", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("gate_bg_mean", None)) else 0.0,
        "gate_separation": float(tgsn_aux.get("gate_separation", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("gate_separation", None)) else 0.0,
        "sim_target_mean": float(tgsn_aux.get("sim_target_mean", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("sim_target_mean", None)) else 0.0,
        "sim_bg_mean": float(tgsn_aux.get("sim_bg_mean", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("sim_bg_mean", None)) else 0.0,
        "sim_separation": float(tgsn_aux.get("sim_separation", torch.tensor(0.0)).mean().item())
        if torch.is_tensor(tgsn_aux.get("sim_separation", None)) else 0.0,
    }

    if extra_metrics is not None:
        metrics.update(extra_metrics)

    for name, tmap in maps.items():
        overlay = tensor_hw_to_overlay(search_tensor, tmap, cfg.data.mean, cfg.data.std, out_size)
        overlay_path = os.path.join(save_dir, f"{prefix}_{name}_overlay.png")
        save_overlay_with_box(
            overlay,
            gt_box_norm.detach().cpu(),
            overlay_path,
            f"{name} + GT",
        )
        save_metrics_text(overlay_path, metrics)

        plt.figure(figsize=(5, 5))
        plt.imshow(tmap.detach().cpu().numpy(), cmap="jet")
        plt.colorbar()
        plt.title(name)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}_{name}_map.png"))
        plt.close()

    panel = Image.new("RGB", (440, 300), color=(0, 0, 0))
    draw = ImageDraw.Draw(panel)
    draw_metrics_panel(draw, metrics, x=10, y=10, line_height=18, pad=8)
    panel.save(os.path.join(save_dir, f"{prefix}_metrics_panel.png"))

    with open(os.path.join(save_dir, f"{prefix}_tgsn_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


# =========================================================
# Safe numeric helpers
# =========================================================

def safe_nan_to_num(x: torch.Tensor, nan: float = 0.0, posinf: float = 1.0, neginf: float = 0.0) -> torch.Tensor:
    return torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)


def sanitize_cxcywh_unit(
    boxes: torch.Tensor,
    min_size: float = 0.05,
    max_size: float = 1.0,
) -> torch.Tensor:
    boxes = torch.nan_to_num(
        boxes.clone(),
        nan=0.5,
        posinf=1.0,
        neginf=0.0,
    )

    cx = boxes[..., 0].clamp(0.0, 1.0)
    cy = boxes[..., 1].clamp(0.0, 1.0)
    w = boxes[..., 2].clamp(min=float(min_size), max=float(max_size))
    h = boxes[..., 3].clamp(min=float(min_size), max=float(max_size))

    return torch.stack([cx, cy, w, h], dim=-1)


def sanitize_xywh_img(
    boxes_xywh: torch.Tensor,
    image_sizes: torch.Tensor,
    min_size: float = 2.0,
) -> torch.Tensor:
    boxes = torch.nan_to_num(
        boxes_xywh.clone(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    image_sizes = torch.nan_to_num(
        image_sizes.clone(),
        nan=1.0,
        posinf=1.0,
        neginf=1.0,
    )

    W = image_sizes[..., 0].clamp_min(float(min_size))
    H = image_sizes[..., 1].clamp_min(float(min_size))

    x = boxes[..., 0].clamp_min(0.0)
    y = boxes[..., 1].clamp_min(0.0)
    w = boxes[..., 2].clamp_min(float(min_size))
    h = boxes[..., 3].clamp_min(float(min_size))

    x = torch.minimum(x, W - 1.0)
    y = torch.minimum(y, H - 1.0)

    x2 = torch.minimum(x + w, W)
    y2 = torch.minimum(y + h, H)

    w_new = (x2 - x).clamp_min(float(min_size))
    h_new = (y2 - y).clamp_min(float(min_size))

    x = torch.minimum(x, W - w_new).clamp_min(0.0)
    y = torch.minimum(y, H - h_new).clamp_min(0.0)

    return torch.stack([x, y, w_new, h_new], dim=-1)


def safe_box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    boxes = sanitize_cxcywh_unit(boxes)
    return box_cxcywh_to_xyxy(boxes)


def compute_batch_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    pred_xyxy = safe_box_cxcywh_to_xyxy(pred_boxes)
    target_xyxy = safe_box_cxcywh_to_xyxy(target_boxes)
    return matched_box_iou(pred_xyxy, target_xyxy).clamp(0.0, 1.0)


def compute_batch_iou_xywh(pred_boxes_xywh: torch.Tensor, target_boxes_xywh: torch.Tensor) -> torch.Tensor:
    pred_boxes_xywh = safe_nan_to_num(pred_boxes_xywh, nan=0.0, posinf=0.0, neginf=0.0)
    target_boxes_xywh = safe_nan_to_num(target_boxes_xywh, nan=0.0, posinf=0.0, neginf=0.0)

    pred_xyxy = torch.stack(
        [
            pred_boxes_xywh[:, 0],
            pred_boxes_xywh[:, 1],
            pred_boxes_xywh[:, 0] + pred_boxes_xywh[:, 2],
            pred_boxes_xywh[:, 1] + pred_boxes_xywh[:, 3],
        ],
        dim=-1,
    )

    tgt_xyxy = torch.stack(
        [
            target_boxes_xywh[:, 0],
            target_boxes_xywh[:, 1],
            target_boxes_xywh[:, 0] + target_boxes_xywh[:, 2],
            target_boxes_xywh[:, 1] + target_boxes_xywh[:, 3],
        ],
        dim=-1,
    )
    return matched_box_iou(pred_xyxy, tgt_xyxy).clamp(0.0, 1.0)


def build_quality_targets(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        iou = compute_batch_iou(pred_boxes.detach(), target_boxes.detach())
        if valid_mask.ndim == 2:
            valid = valid_mask.float().view(-1)
        else:
            valid = valid_mask.float()
        quality = (iou * valid).unsqueeze(-1)
    return safe_nan_to_num(quality, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def smooth_box_update(
    prev_box: torch.Tensor,
    pred_box: torch.Tensor,
    alpha: float = 0.30,
    max_center_shift: float = 0.12,
    min_scale: float = 0.85,
    max_scale: float = 1.20,
) -> torch.Tensor:
    prev_box = sanitize_cxcywh_unit(prev_box)
    pred_box = sanitize_cxcywh_unit(pred_box)

    prev_c = prev_box[:, 0:2]
    prev_s = prev_box[:, 2:4]

    pred_c = pred_box[:, 0:2]
    pred_s = pred_box[:, 2:4]

    delta_c = (pred_c - prev_c).clamp(-max_center_shift, max_center_shift)
    scale_ratio = (pred_s / prev_s.clamp(min=1e-6)).clamp(min_scale, max_scale)

    new_c = prev_c + alpha * delta_c
    new_s = prev_s * ((1.0 - alpha) + alpha * scale_ratio)

    fused = torch.cat([new_c, new_s], dim=-1)
    return sanitize_cxcywh_unit(fused)


def size_aspect_stability_loss(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
    aspect_weight: float = 0.5,
) -> torch.Tensor:
    pred_boxes = sanitize_cxcywh_unit(pred_boxes)
    target_boxes = sanitize_cxcywh_unit(target_boxes)

    pred_w = pred_boxes[:, 2].clamp(min=1e-4)
    pred_h = pred_boxes[:, 3].clamp(min=1e-4)
    tgt_w = target_boxes[:, 2].clamp(min=1e-4)
    tgt_h = target_boxes[:, 3].clamp(min=1e-4)

    size_loss = (pred_w - tgt_w).abs() + (pred_h - tgt_h).abs()

    pred_ratio = torch.log(pred_w / pred_h)
    tgt_ratio = torch.log(tgt_w / tgt_h)
    aspect_loss = (pred_ratio - tgt_ratio).abs()

    total = safe_nan_to_num(size_loss + aspect_weight * aspect_loss, nan=0.0, posinf=10.0, neginf=10.0)

    if valid_mask.ndim == 2:
        valid_mask = valid_mask.view(-1)
    valid_mask = valid_mask.float()
    denom = valid_mask.sum().clamp_min(1.0)
    return (total * valid_mask).sum() / denom


def temporal_box_smooth_loss(
    prev_box: torch.Tensor,
    curr_box: torch.Tensor,
    valid_mask: torch.Tensor,
    center_weight: float = 1.0,
    size_weight: float = 0.5,
) -> torch.Tensor:
    prev_box = sanitize_cxcywh_unit(prev_box)
    curr_box = sanitize_cxcywh_unit(curr_box)

    if valid_mask.ndim == 2:
        valid_mask = valid_mask.view(-1)
    valid_mask = valid_mask.float()

    center_loss = (curr_box[:, 0:2] - prev_box[:, 0:2]).abs().mean(dim=-1)
    size_loss = (curr_box[:, 2:4] - prev_box[:, 2:4]).abs().mean(dim=-1)
    total = safe_nan_to_num(center_weight * center_loss + size_weight * size_loss, nan=0.0, posinf=10.0, neginf=10.0)

    denom = valid_mask.sum().clamp_min(1.0)
    return (total * valid_mask).sum() / denom


# =========================================================
# Raw-frame online recrop helpers
# =========================================================

def split_path_batch(path_batch) -> List[List[str]]:
    if isinstance(path_batch, str):
        return [path_batch.split("\n")]
    if isinstance(path_batch, list):
        return [str(x).split("\n") for x in path_batch]
    raise TypeError(f"Unsupported path batch type: {type(path_batch)}")


def image_box_to_crop_xyxy(
    box_xywh_img: np.ndarray,
    crop_info: Dict[str, float],
) -> np.ndarray:
    x, y, w, h = box_xywh_img.astype(np.float32)

    crop_x1 = float(crop_info["crop_x1"])
    crop_y1 = float(crop_info["crop_y1"])
    crop_size = float(crop_info["crop_size"])
    output_size = float(crop_info["output_size"])

    scale = output_size / max(crop_size, 1e-6)

    x1 = (x - crop_x1) * scale
    y1 = (y - crop_y1) * scale
    x2 = (x + w - crop_x1) * scale
    y2 = (y + h - crop_y1) * scale

    return np.array([x1, y1, x2, y2], dtype=np.float32)


def image_box_to_crop_norm_cxcywh(
    box_xywh_img: np.ndarray,
    crop_info: Dict[str, float],
) -> np.ndarray:
    xyxy = image_box_to_crop_xyxy(box_xywh_img, crop_info)
    size = int(crop_info["output_size"])

    x1, y1, x2, y2 = xyxy
    x1 = np.clip(x1, 0.0, size - 1.0)
    y1 = np.clip(y1, 0.0, size - 1.0)
    x2 = np.clip(x2, 0.0, size - 1.0)
    y2 = np.clip(y2, 0.0, size - 1.0)

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    cx = (x1 + x2) * 0.5 / float(size)
    cy = (y1 + y2) * 0.5 / float(size)
    w = max((x2 - x1) / float(size), 5e-2)
    h = max((y2 - y1) / float(size), 5e-2)
    return np.array([cx, cy, w, h], dtype=np.float32)


def crop_norm_cxcywh_to_image_xywh(
    box_norm_cxcywh: np.ndarray,
    crop_info: Dict[str, float],
) -> np.ndarray:
    cx_n, cy_n, w_n, h_n = box_norm_cxcywh.astype(np.float32)

    cx_n = np.nan_to_num(cx_n, nan=0.5, posinf=1.0, neginf=0.0)
    cy_n = np.nan_to_num(cy_n, nan=0.5, posinf=1.0, neginf=0.0)
    w_n = np.clip(np.nan_to_num(w_n, nan=0.2, posinf=1.0, neginf=0.05), 0.05, 1.0)
    h_n = np.clip(np.nan_to_num(h_n, nan=0.2, posinf=1.0, neginf=0.05), 0.05, 1.0)

    crop_x1 = float(crop_info["crop_x1"])
    crop_y1 = float(crop_info["crop_y1"])
    crop_size = float(crop_info["crop_size"])
    orig_w = float(crop_info["orig_w"])
    orig_h = float(crop_info["orig_h"])

    cx = crop_x1 + cx_n * crop_size
    cy = crop_y1 + cy_n * crop_size
    w = w_n * crop_size
    h = h_n * crop_size

    x = cx - 0.5 * w
    y = cy - 0.5 * h

    x = np.clip(x, 0.0, max(0.0, orig_w - 1.0))
    y = np.clip(y, 0.0, max(0.0, orig_h - 1.0))
    w = np.clip(w, 2.0, max(2.0, orig_w - x))
    h = np.clip(h, 2.0, max(2.0, orig_h - y))

    if x + w > orig_w:
        x = max(0.0, orig_w - w)
    if y + h > orig_h:
        y = max(0.0, orig_h - h)

    return np.array([x, y, w, h], dtype=np.float32)


def pil_to_model_tensor(
    img: Image.Image,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    device: torch.device,
) -> torch.Tensor:
    arr = np.array(ensure_pil_rgb(img), dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    x = torch.from_numpy(arr)
    mean_t = torch.tensor(mean, dtype=x.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(3, 1, 1)
    x = (x - mean_t) / std_t
    return x.to(device)


def detach_state_list(h_prev_list):
    if h_prev_list is None:
        return None
    out = []
    for h in h_prev_list:
        if torch.is_tensor(h):
            out.append(h.detach().clone())
        else:
            out.append(h)
    return out


# =========================================================
# Training phase helpers
# =========================================================

def get_training_phase(cfg, epoch: int) -> str:
    tgsn_only_epochs = int(getattr(cfg.train, "tgsn_only_epochs", 5))
    return "tgsn_only" if epoch <= tgsn_only_epochs else "full"


def get_teacher_force_prob(cfg, epoch: int, phase: str) -> float:
    if phase == "tgsn_only":
        return 1.0

    if not bool(getattr(cfg.train, "use_teacher_force_schedule", True)):
        return float(getattr(cfg.train, "teacher_force_prob", 0.2))

    p_start = float(getattr(cfg.train, "teacher_force_prob_start", 0.25))
    p_mid = float(getattr(cfg.train, "teacher_force_prob_mid", 0.10))
    p_end = float(getattr(cfg.train, "teacher_force_prob_end", 0.02))
    e_mid = int(getattr(cfg.train, "teacher_force_mid_epoch", 10))
    e_end = int(getattr(cfg.train, "teacher_force_end_epoch", 25))

    if epoch <= e_mid:
        r = (epoch - 1) / max(e_mid - 1, 1)
        return p_start + r * (p_mid - p_start)
    if epoch <= e_end:
        r = (epoch - e_mid) / max(e_end - e_mid, 1)
        return p_mid + r * (p_end - p_mid)
    return p_end


def init_template_memory(
    template: torch.Tensor,
    template_bbox: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if template.dim() == 4:
        template = template.unsqueeze(1)
    B, K = template.shape[0], template.shape[1]
    bbox_mem = template_bbox.unsqueeze(1).repeat(1, K, 1)
    return template, bbox_mem


def conservative_template_update(
    template_memory: torch.Tensor,
    template_bbox_memory: torch.Tensor,
    candidate_template: Optional[torch.Tensor],
    candidate_bbox: Optional[torch.Tensor],
    accept_mask: torch.Tensor,
    keep_initial_template: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if candidate_template is None or candidate_bbox is None:
        return template_memory, template_bbox_memory

    B, K = template_memory.shape[:2]
    accept_mask_img = accept_mask.view(B, 1, 1, 1, 1).bool()
    accept_mask_box = accept_mask.view(B, 1, 1).bool()

    if K <= 1:
        new_mem = torch.where(accept_mask_img, candidate_template.unsqueeze(1), template_memory)
        new_bbox = torch.where(accept_mask_box, candidate_bbox.unsqueeze(1), template_bbox_memory)
        return new_mem, new_bbox

    if keep_initial_template and K >= 2:
        shifted_mem = torch.cat(
            [template_memory[:, :1], template_memory[:, 2:], candidate_template.unsqueeze(1)],
            dim=1,
        )
        shifted_bbox = torch.cat(
            [template_bbox_memory[:, :1], template_bbox_memory[:, 2:], candidate_bbox.unsqueeze(1)],
            dim=1,
        )
    else:
        shifted_mem = torch.cat(
            [template_memory[:, 1:], candidate_template.unsqueeze(1)],
            dim=1,
        )
        shifted_bbox = torch.cat(
            [template_bbox_memory[:, 1:], candidate_bbox.unsqueeze(1)],
            dim=1,
        )

    new_mem = torch.where(accept_mask_img, shifted_mem, template_memory)
    new_bbox = torch.where(accept_mask_box, shifted_bbox, template_bbox_memory)
    return new_mem, new_bbox


# =========================================================
# TGSN-only loss
# =========================================================

def compute_tgsn_losses_from_aux(
    tgsn_aux: Optional[Dict[str, Any]],
    cfg,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    zero = torch.zeros((), device=device)

    if tgsn_aux is None:
        return zero, {
            "loss_tgsn_gate": 0.0,
            "loss_tgsn_sep": 0.0,
            "gate_target_mean": 0.0,
            "gate_bg_mean": 0.0,
            "gate_separation": 0.0,
            "sim_target_mean": 0.0,
            "sim_bg_mean": 0.0,
            "sim_separation": 0.0,
        }

    gate_logits = tgsn_aux.get("gate_logits", None)
    gate = tgsn_aux.get("gate", None)
    search_token_mask = tgsn_aux.get("search_token_mask", None)
    similarity = tgsn_aux.get("similarity", None)

    if gate_logits is None or gate is None or search_token_mask is None:
        return zero, {
            "loss_tgsn_gate": 0.0,
            "loss_tgsn_sep": 0.0,
            "gate_target_mean": 0.0,
            "gate_bg_mean": 0.0,
            "gate_separation": 0.0,
            "sim_target_mean": 0.0,
            "sim_bg_mean": 0.0,
            "sim_separation": 0.0,
        }

    gate_logits = safe_nan_to_num(gate_logits.float(), nan=0.0, posinf=20.0, neginf=-20.0)
    gate = safe_nan_to_num(gate.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    target_mask = safe_nan_to_num(search_token_mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

    if target_mask.ndim == 2:
        target_mask = target_mask.unsqueeze(-1)

    bg_mask = 1.0 - target_mask

    pos_weight = torch.tensor(
        [float(getattr(cfg.loss, "tgsn_pos_weight", 2.0))],
        dtype=gate_logits.dtype,
        device=gate_logits.device,
    )

    gate_bce = F.binary_cross_entropy_with_logits(
        gate_logits,
        target_mask,
        pos_weight=pos_weight,
        reduction="mean",
    )
    gate_bce = gate_bce * float(getattr(cfg.loss, "tgsn_gate_boost", 5.0))

    num_pos = target_mask.sum().clamp_min(1.0)
    num_neg = bg_mask.sum().clamp_min(1.0)

    gate_target_mean = (gate * target_mask).sum() / num_pos
    gate_bg_mean = (gate * bg_mask).sum() / num_neg
    gate_sep = gate_target_mean - gate_bg_mean
    loss_sep = -gate_sep

    if similarity is not None:
        similarity = safe_nan_to_num(similarity.float(), nan=0.0, posinf=10.0, neginf=-10.0)
        sim_target_mean = (similarity * target_mask).sum() / num_pos
        sim_bg_mean = (similarity * bg_mask).sum() / num_neg
        sim_sep = sim_target_mean - sim_bg_mean
    else:
        sim_target_mean = zero
        sim_bg_mean = zero
        sim_sep = zero

    total_tgsn = (
        float(getattr(cfg.loss, "tgsn_gate_weight", 1.0)) * gate_bce
        + float(getattr(cfg.loss, "tgsn_sep_weight", 5.0)) * loss_sep
    )
    total_tgsn = safe_nan_to_num(total_tgsn, nan=0.0, posinf=10.0, neginf=10.0)

    stats = {
        "loss_tgsn_gate": float(gate_bce.detach().item()),
        "loss_tgsn_sep": float(loss_sep.detach().item()),
        "gate_target_mean": float(gate_target_mean.detach().item()),
        "gate_bg_mean": float(gate_bg_mean.detach().item()),
        "gate_separation": float(gate_sep.detach().item()),
        "sim_target_mean": float(sim_target_mean.detach().item()),
        "sim_bg_mean": float(sim_bg_mean.detach().item()),
        "sim_separation": float(sim_sep.detach().item()),
    }
    return total_tgsn, stats


# =========================================================
# Scheduler / history / checkpoint
# =========================================================

class WarmupCosineScheduler:
    def __init__(self, optimizer, base_lr, min_lr, total_epochs, warmup_epochs=5):
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(max(0, warmup_epochs))
        self.last_epoch = 0

    def step(self):
        self.last_epoch += 1
        lr = self.get_lr(self.last_epoch)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_lr(self, epoch: int) -> float:
        if self.warmup_epochs > 0 and epoch <= self.warmup_epochs:
            return self.base_lr * (epoch / float(self.warmup_epochs))

        if self.total_epochs <= self.warmup_epochs:
            return self.min_lr

        progress = (epoch - self.warmup_epochs) / float(self.total_epochs - self.warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def state_dict(self):
        return {
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "total_epochs": self.total_epochs,
            "warmup_epochs": self.warmup_epochs,
            "last_epoch": self.last_epoch,
        }

    def load_state_dict(self, state_dict):
        self.base_lr = state_dict["base_lr"]
        self.min_lr = state_dict["min_lr"]
        self.total_epochs = state_dict["total_epochs"]
        self.warmup_epochs = state_dict["warmup_epochs"]
        self.last_epoch = state_dict["last_epoch"]
        lr = self.get_lr(self.last_epoch)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr


def init_empty_history() -> Dict[str, List[float]]:
    return {
        "train_loss": [],
        "train_iou": [],
        "train_score": [],
        "train_score_tgt": [],
        "train_loss_tgsn_gate": [],
        "train_loss_tgsn_sep": [],
        "train_gate_target_mean": [],
        "train_gate_bg_mean": [],
        "train_gate_separation": [],
        "train_sim_target_mean": [],
        "train_sim_bg_mean": [],
        "train_sim_separation": [],
        "val_loss": [],
        "val_iou": [],
        "val_score": [],
        "val_score_tgt": [],
        "val_loss_tgsn_gate": [],
        "val_loss_tgsn_sep": [],
        "val_gate_target_mean": [],
        "val_gate_bg_mean": [],
        "val_gate_separation": [],
        "val_sim_target_mean": [],
        "val_sim_bg_mean": [],
        "val_sim_separation": [],
        "lr": [],
    }


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    epoch: int,
    history: Dict[str, List[float]],
    save_path: str,
) -> None:
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "history": history,
    }
    torch.save(state, save_path)


# =========================================================
# Freeze / unfreeze
# =========================================================

def set_requires_grad(module: Optional[torch.nn.Module], flag: bool) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = flag


def set_trainable_state_for_epoch(model, cfg, epoch: int) -> str:
    phase = get_training_phase(cfg, epoch)

    # always train patch embed + TGSN in both phases
    set_requires_grad(getattr(model, "patch_embed", None), True)
    set_requires_grad(getattr(model, "tgsn", None), True)

    if phase == "tgsn_only":
        set_requires_grad(getattr(model, "backbone", None), False)
        set_requires_grad(getattr(model, "sa_assm", None), False)
        set_requires_grad(getattr(model, "air", None), False)
        set_requires_grad(getattr(model, "box_head", None), False)
        return "tgsn_only"

    set_requires_grad(getattr(model, "backbone", None), True)
    set_requires_grad(getattr(model, "sa_assm", None), bool(getattr(cfg.model, "use_sa_assm", False)))
    set_requires_grad(getattr(model, "air", None), bool(getattr(cfg.model, "use_air", False)))
    set_requires_grad(getattr(model, "box_head", None), True)
    return "full_train"


def count_trainable_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = 0
    trainable = 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total


# =========================================================
# Batch parsing
# =========================================================

def parse_sequence_batch(batch: Dict[str, torch.Tensor]):
    template = batch["template"].float()
    target_score = batch["target_score"].float()
    valid_seq = batch["valid_seq"].float()

    template_bbox = batch["template_bbox"].float()
    search_gt_bbox_xywh_img_seq = batch["search_gt_bbox_xywh_img_seq"].float()
    search_image_size_seq = batch["search_image_size_seq"].float()
    template_gt_bbox_xywh_img_seq = batch["template_gt_bbox_xywh_img_seq"].float()

    search_image_paths = split_path_batch(batch["search_image_paths_str"])

    return {
        "template": template,
        "target_score": target_score,
        "valid_seq": valid_seq,
        "template_bbox": template_bbox,
        "search_gt_bbox_xywh_img_seq": search_gt_bbox_xywh_img_seq,
        "search_image_size_seq": search_image_size_seq,
        "template_gt_bbox_xywh_img_seq": template_gt_bbox_xywh_img_seq,
        "search_image_paths": search_image_paths,
    }


# =========================================================
# Core rollout
# =========================================================

def run_sequence_rollout(
    model,
    criterion,
    batch,
    device,
    cfg,
    epoch: int,
    is_train: bool,
):
    phase = get_training_phase(cfg, epoch)

    data = parse_sequence_batch(batch)

    template = data["template"].to(device, non_blocking=True)
    target_score = data["target_score"].to(device, non_blocking=True)
    valid_seq = data["valid_seq"].to(device, non_blocking=True)

    template_bbox = data["template_bbox"].to(device, non_blocking=True)
    search_gt_bbox_xywh_img_seq = data["search_gt_bbox_xywh_img_seq"].to(device, non_blocking=True)
    search_image_size_seq = data["search_image_size_seq"].to(device, non_blocking=True)
    search_image_paths = data["search_image_paths"]

    B = template.shape[0]
    T = search_gt_bbox_xywh_img_seq.shape[1]

    if valid_seq.dim() == 3 and valid_seq.size(-1) == 1:
        valid_seq = valid_seq.squeeze(-1)

    template_memory, template_bbox_memory = init_template_memory(template, template_bbox)
    h_prev_list = None
    prev_pred_img_box = data["template_gt_bbox_xywh_img_seq"][:, -1].to(device, non_blocking=True).clone()

    teacher_force_prob = get_teacher_force_prob(cfg, epoch, phase)

    use_template_update = bool(getattr(cfg.train, "use_template_update_training", True))
    template_update_interval = int(getattr(cfg.train, "train_template_update_interval", 5))
    template_update_score_thr = float(getattr(cfg.train, "train_template_update_score_threshold", 0.45))
    template_update_start_epoch = max(int(getattr(cfg.train, "template_update_warmup_epoch", 6)), int(getattr(cfg.train, "tgsn_only_epochs", 5)) + 1)

    search_factor = float(getattr(cfg.data, "search_factor", 4.0))
    template_factor = float(getattr(cfg.data, "template_factor", 2.0))

    rollout_alpha = float(getattr(cfg.train, "rollout_box_blend_alpha", 0.30))
    rollout_center_shift = float(getattr(cfg.train, "rollout_max_center_shift", 0.12))
    rollout_min_scale = float(getattr(cfg.train, "rollout_min_scale", 0.85))
    rollout_max_scale = float(getattr(cfg.train, "rollout_max_scale", 1.20))

    size_loss_weight = float(getattr(cfg.train, "size_loss_weight", 1.0))
    aspect_loss_weight = float(getattr(cfg.train, "aspect_loss_weight", 0.5))
    temporal_box_smooth_weight = float(getattr(cfg.train, "temporal_box_smooth_weight", 0.2))

    temporal_weights = getattr(cfg.train, "temporal_loss_weights", None)
    if temporal_weights is None or len(temporal_weights) < T:
        temporal_weights = [1.0 / float(T) for _ in range(T)]
    else:
        temporal_weights = list(temporal_weights[:T])

    loss_total = template.new_zeros(())
    norm_w = 0.0

    stats_accum = {
        "loss": 0.0,
        "iou": 0.0,
        "score": 0.0,
        "score_tgt": 0.0,
        "loss_tgsn_gate": 0.0,
        "loss_tgsn_sep": 0.0,
        "gate_target_mean": 0.0,
        "gate_bg_mean": 0.0,
        "gate_separation": 0.0,
        "sim_target_mean": 0.0,
        "sim_bg_mean": 0.0,
        "sim_separation": 0.0,
        "skip_batch": False,
        "skip_reason": "",
        "phase": phase,
    }

    last_outputs = None
    last_search_tensor = None
    last_gt_crop_box = None

    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)

    for t in range(T):
        gt_box_img_t = search_gt_bbox_xywh_img_seq[:, t]
        img_size_t = search_image_size_seq[:, t]
        valid_t = valid_seq[:, t]

        if phase == "tgsn_only":
            driver_img_box = gt_box_img_t.detach()
        else:
            if is_train:
                if torch.rand(1).item() < teacher_force_prob:
                    driver_img_box = gt_box_img_t.detach()
                else:
                    driver_img_box = 0.7 * prev_pred_img_box.detach() + 0.3 * gt_box_img_t.detach()
            else:
                driver_img_box = prev_pred_img_box.detach()

        driver_img_box = sanitize_xywh_img(driver_img_box, img_size_t)

        search_tensors = []
        gt_crop_boxes = []
        crop_infos = []

        for b in range(B):
            raw_path = search_image_paths[b][t]
            raw_img = open_image_rgb(raw_path)

            driver_np = driver_img_box[b].detach().cpu().numpy().astype(np.float32)
            driver_np = clip_box_xywh(driver_np, raw_img.size[0], raw_img.size[1])

            crop_img, _, crop_info = sample_target(
                raw_img,
                driver_np,
                search_area_factor=search_factor,
                output_size=cfg.model.search_size,
            )

            gt_np = gt_box_img_t[b].detach().cpu().numpy().astype(np.float32)
            gt_crop_norm = image_box_to_crop_norm_cxcywh(gt_np, crop_info)

            search_tensors.append(pil_to_model_tensor(crop_img, mean, std, device))
            gt_crop_boxes.append(gt_crop_norm)
            crop_infos.append(crop_info)

        search_t = torch.stack(search_tensors, dim=0)
        gt_crop_box_t = torch.tensor(np.stack(gt_crop_boxes, axis=0), dtype=torch.float32, device=device)
        gt_crop_box_t = sanitize_cxcywh_unit(gt_crop_box_t)

        if template_memory.size(1) == 1:
            template_input = template_memory[:, 0]
            template_bbox_input = template_bbox_memory[:, 0]
            template_bbox_seq_input = None
        else:
            template_input = template_memory
            template_bbox_input = template_bbox_memory[:, -1]
            template_bbox_seq_input = template_bbox_memory

        outputs = model(
            template=template_input,
            search=search_t,
            template_bbox=template_bbox_input,
            search_bbox=gt_crop_box_t,
            template_bbox_seq=template_bbox_seq_input,
            h_prev_list=detach_state_list(h_prev_list),
            return_aux=True,
        )

        pred_boxes = sanitize_cxcywh_unit(outputs["pred_boxes"].float())
        pred_scores = safe_nan_to_num(outputs["pred_scores"].float(), nan=0.0, posinf=10.0, neginf=-10.0)

        # TGSN loss is always computed
        tgsn_loss, tgsn_stats = compute_tgsn_losses_from_aux(
            outputs.get("tgsn_aux", None),
            cfg=cfg,
            device=device,
        )

        if phase == "tgsn_only":
            step_loss = tgsn_loss
            pred_for_stats = pred_boxes
            quality_targets = target_score.expand_as(pred_scores).detach()
        else:
            if is_train and torch.rand(1).item() < teacher_force_prob:
                prev_crop_ref = gt_crop_box_t.detach()
            else:
                prev_crop_ref = pred_boxes.detach()

            smoothed_pred_crop = smooth_box_update(
                prev_box=prev_crop_ref,
                pred_box=pred_boxes,
                alpha=rollout_alpha,
                max_center_shift=rollout_center_shift,
                min_scale=rollout_min_scale,
                max_scale=rollout_max_scale,
            )
            smoothed_pred_crop = sanitize_cxcywh_unit(smoothed_pred_crop)

            quality_targets = build_quality_targets(
                pred_boxes=smoothed_pred_crop,
                target_boxes=gt_crop_box_t,
                valid_mask=valid_t,
            )
            quality_targets = torch.maximum(quality_targets, target_score * 0.4)
            quality_targets = safe_nan_to_num(quality_targets, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

            base_loss, _ = criterion(
                pred_boxes=smoothed_pred_crop.float(),
                pred_scores=pred_scores.float(),
                target_boxes=gt_crop_box_t.float(),
                target_scores=quality_targets.float(),
                tgsn_aux=outputs.get("tgsn_aux", None),
                return_aux=True,
            )
            base_loss = safe_nan_to_num(base_loss, nan=0.0, posinf=10.0, neginf=10.0)

            loss_size_aspect = size_aspect_stability_loss(
                pred_boxes=smoothed_pred_crop,
                target_boxes=gt_crop_box_t,
                valid_mask=valid_t,
                aspect_weight=aspect_loss_weight,
            )

            loss_temporal_box = temporal_box_smooth_loss(
                prev_box=pred_boxes.detach(),
                curr_box=smoothed_pred_crop,
                valid_mask=valid_t,
                center_weight=1.0,
                size_weight=0.5,
            )

            step_loss = (
                base_loss
                + size_loss_weight * loss_size_aspect
                + temporal_box_smooth_weight * loss_temporal_box
                + tgsn_loss
            )
            step_loss = safe_nan_to_num(step_loss, nan=0.0, posinf=10.0, neginf=10.0)
            pred_for_stats = smoothed_pred_crop

        # update next image-space box
        pred_img_boxes = []
        for b in range(B):
            pred_crop_np = pred_for_stats[b].detach().cpu().numpy().astype(np.float32)
            pred_img_np = crop_norm_cxcywh_to_image_xywh(pred_crop_np, crop_infos[b])
            pred_img_boxes.append(pred_img_np)
        pred_img_boxes = torch.tensor(np.stack(pred_img_boxes, axis=0), dtype=torch.float32, device=device)
        pred_img_boxes = sanitize_xywh_img(pred_img_boxes, img_size_t)

        if (
            phase == "full"
            and use_template_update
            and epoch >= template_update_start_epoch
            and template_update_interval > 0
            and ((t + 1) % template_update_interval == 0)
        ):
            pred_score_sig = pred_scores.detach().sigmoid().view(-1)
            iou_img = compute_batch_iou_xywh(pred_img_boxes.detach(), gt_box_img_t.detach())
            accept_mask = (
                (pred_score_sig >= template_update_score_thr)
                & (iou_img >= 0.55)
                & (valid_t.view(-1) > 0.5)
            )

            candidate_templates = []
            candidate_template_boxes = []

            for b in range(B):
                raw_path = search_image_paths[b][t]
                raw_img = open_image_rgb(raw_path)

                cand_box_np = pred_img_boxes[b].detach().cpu().numpy().astype(np.float32)
                cand_box_np = clip_box_xywh(cand_box_np, raw_img.size[0], raw_img.size[1])

                tpl_img, tpl_box_xyxy, _ = sample_target(
                    raw_img,
                    cand_box_np,
                    search_area_factor=template_factor,
                    output_size=cfg.model.template_size,
                )

                tpl_tensor = pil_to_model_tensor(tpl_img, mean, std, device)
                tpl_box_xyxy = np.clip(tpl_box_xyxy, 0.0, cfg.model.template_size - 1.0)
                tpl_box_norm = np.array(
                    [
                        ((tpl_box_xyxy[0] + tpl_box_xyxy[2]) * 0.5) / float(cfg.model.template_size),
                        ((tpl_box_xyxy[1] + tpl_box_xyxy[3]) * 0.5) / float(cfg.model.template_size),
                        max((tpl_box_xyxy[2] - tpl_box_xyxy[0]) / float(cfg.model.template_size), 5e-2),
                        max((tpl_box_xyxy[3] - tpl_box_xyxy[1]) / float(cfg.model.template_size), 5e-2),
                    ],
                    dtype=np.float32,
                )

                candidate_templates.append(tpl_tensor)
                candidate_template_boxes.append(tpl_box_norm)

            candidate_templates = torch.stack(candidate_templates, dim=0)
            candidate_template_boxes = torch.tensor(
                np.stack(candidate_template_boxes, axis=0), dtype=torch.float32, device=device
            )

            template_memory, template_bbox_memory = conservative_template_update(
                template_memory=template_memory,
                template_bbox_memory=template_bbox_memory,
                candidate_template=candidate_templates,
                candidate_bbox=candidate_template_boxes,
                accept_mask=accept_mask,
                keep_initial_template=bool(getattr(cfg.train, "keep_initial_template", True)),
            )

        w_t = float(temporal_weights[t])
        loss_total = loss_total + w_t * step_loss
        norm_w += w_t

        with torch.no_grad():
            iou_t = compute_batch_iou(pred_for_stats.detach(), gt_crop_box_t.detach()).mean()
            score_t = pred_scores.detach().sigmoid().mean()
            score_tgt_t = quality_targets.detach().mean()

            stats_accum["loss"] += w_t * float(step_loss.item())
            stats_accum["iou"] += w_t * float(iou_t.item())
            stats_accum["score"] += w_t * float(score_t.item())
            stats_accum["score_tgt"] += w_t * float(score_tgt_t.item())
            stats_accum["loss_tgsn_gate"] += w_t * float(tgsn_stats["loss_tgsn_gate"])
            stats_accum["loss_tgsn_sep"] += w_t * float(tgsn_stats["loss_tgsn_sep"])
            stats_accum["gate_target_mean"] += w_t * float(tgsn_stats["gate_target_mean"])
            stats_accum["gate_bg_mean"] += w_t * float(tgsn_stats["gate_bg_mean"])
            stats_accum["gate_separation"] += w_t * float(tgsn_stats["gate_separation"])
            stats_accum["sim_target_mean"] += w_t * float(tgsn_stats["sim_target_mean"])
            stats_accum["sim_bg_mean"] += w_t * float(tgsn_stats["sim_bg_mean"])
            stats_accum["sim_separation"] += w_t * float(tgsn_stats["sim_separation"])

        prev_pred_img_box = pred_img_boxes.detach().clone()
        h_prev_list = detach_state_list(outputs.get("h_next_list", None))

        last_outputs = outputs
        last_search_tensor = search_t
        last_gt_crop_box = gt_crop_box_t

    loss_total = loss_total / max(norm_w, 1e-6)
    loss_total = safe_nan_to_num(loss_total, nan=0.0, posinf=10.0, neginf=10.0)

    for k in [
        "loss",
        "iou",
        "score",
        "score_tgt",
        "loss_tgsn_gate",
        "loss_tgsn_sep",
        "gate_target_mean",
        "gate_bg_mean",
        "gate_separation",
        "sim_target_mean",
        "sim_bg_mean",
        "sim_separation",
    ]:
        stats_accum[k] /= max(norm_w, 1e-6)

    return loss_total, stats_accum, last_outputs, last_search_tensor, last_gt_crop_box


# =========================================================
# Train / val
# =========================================================

def train_one_epoch(
    model,
    criterion,
    optimizer,
    scaler,
    loader,
    device,
    cfg,
    epoch: int,
    total_epochs: int,
    preview_dir: str,
):
    model.train()
    phase = get_training_phase(cfg, epoch)

    loss_meter = AverageMeter("loss")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_tgt_meter = AverageMeter("score_tgt")
    loss_tgsn_gate_meter = AverageMeter("loss_tgsn_gate")
    loss_tgsn_sep_meter = AverageMeter("loss_tgsn_sep")
    gate_target_meter = AverageMeter("gate_target_mean")
    gate_bg_meter = AverageMeter("gate_bg_mean")
    gate_sep_meter = AverageMeter("gate_separation")
    sim_target_meter = AverageMeter("sim_target_mean")
    sim_bg_meter = AverageMeter("sim_bg_mean")
    sim_sep_meter = AverageMeter("sim_separation")

    num_batches = len(loader)
    start_time = time.time()

    for batch_idx, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)

        # AMP off by default for stability
        with torch.amp.autocast("cuda", enabled=(cfg.train.amp and device.type == "cuda")):
            loss, stats, outputs, search_tensor, target_boxes = run_sequence_rollout(
                model=model,
                criterion=criterion,
                batch=batch,
                device=device,
                cfg=cfg,
                epoch=epoch,
                is_train=True,
            )

        if (loss is None) or bool(stats.get("skip_batch", False)):
            print(
                f"[Warning] Skip train batch epoch={epoch}, batch={batch_idx} | "
                f"reason={stats.get('skip_reason', 'unknown')}"
            )
            optimizer.zero_grad(set_to_none=True)
            continue

        if not torch.isfinite(loss):
            print(f"[Warning] Non-finite loss at epoch={epoch}, batch={batch_idx}. Skip.")
            optimizer.zero_grad(set_to_none=True)
            continue

        if cfg.train.amp and device.type == "cuda":
            scaler.scale(loss).backward()
            if getattr(cfg.train, "clip_grad", None) is not None and cfg.train.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if getattr(cfg.train, "clip_grad", None) is not None and cfg.train.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            optimizer.step()

        loss_meter.update(stats["loss"], 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_tgt_meter.update(stats["score_tgt"], 1)
        loss_tgsn_gate_meter.update(stats["loss_tgsn_gate"], 1)
        loss_tgsn_sep_meter.update(stats["loss_tgsn_sep"], 1)
        gate_target_meter.update(stats["gate_target_mean"], 1)
        gate_bg_meter.update(stats["gate_bg_mean"], 1)
        gate_sep_meter.update(stats["gate_separation"], 1)
        sim_target_meter.update(stats["sim_target_mean"], 1)
        sim_bg_meter.update(stats["sim_bg_mean"], 1)
        sim_sep_meter.update(stats["sim_separation"], 1)

        eta = compute_eta(start_time, batch_idx, num_batches)
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"[Train][{phase}] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_tgt_meter.avg:.4f} | "
            f"TGSNGate {loss_tgsn_gate_meter.avg:.4f} | "
            f"TGSNSep {loss_tgsn_sep_meter.avg:.4f} | "
            f"GateTgt {gate_target_meter.avg:.4f} | "
            f"GateBg {gate_bg_meter.avg:.4f} | "
            f"GateSep {gate_sep_meter.avg:.4f} | "
            f"SimTgt {sim_target_meter.avg:.4f} | "
            f"SimBg {sim_bg_meter.avg:.4f} | "
            f"SimSep {sim_sep_meter.avg:.4f} | "
            f"LR {lr_now:.6e} | ETA {eta}"
        )

        mid_vis_interval = int(getattr(cfg.train, "mid_vis_interval", 500))
        do_mid_vis = (
            outputs is not None
            and mid_vis_interval > 0
            and (batch_idx == 1 or batch_idx % mid_vis_interval == 0)
        )

        if do_mid_vis:
            ensure_dir(preview_dir)

            vis_metrics = {
                "epoch": int(epoch),
                "batch": int(batch_idx),
                "num_batches": int(num_batches),
                "mode": "train",
                "phase": phase,
                "loss": float(stats["loss"]),
                "iou": float(stats["iou"]),
                "score_raw": float(stats["score"]),
                "score_tgt": float(stats["score_tgt"]),
                "tgsn_gate_loss": float(stats["loss_tgsn_gate"]),
                "tgsn_sep_loss": float(stats["loss_tgsn_sep"]),
                "gate_target_mean": float(stats["gate_target_mean"]),
                "gate_bg_mean": float(stats["gate_bg_mean"]),
                "gate_sep": float(stats["gate_separation"]),
                "sim_target_mean": float(stats["sim_target_mean"]),
                "sim_bg_mean": float(stats["sim_bg_mean"]),
                "sim_sep": float(stats["sim_separation"]),
                "lr": float(lr_now),
            }

            save_path = os.path.join(
                preview_dir,
                f"train_epoch_{epoch:03d}_batch_{batch_idx:05d}.jpg",
            )
            title = f"Train Epoch {epoch:03d} Batch {batch_idx:05d} [{phase}]"
            draw_boxes_on_search_image(
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                pred_box_norm=sanitize_cxcywh_unit(outputs["pred_boxes"].detach().cpu())[0],
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
                metrics=vis_metrics,
            )

            probe_dir = os.path.join(
                preview_dir,
                f"train_tgsn_probe_epoch_{epoch:03d}_batch_{batch_idx:05d}",
            )
            save_tgsn_probe_visualization(
                outputs=outputs,
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                cfg=cfg,
                save_dir=probe_dir,
                prefix=f"train_e{epoch:03d}_b{batch_idx:05d}",
                extra_metrics=vis_metrics,
            )

    return {
        "loss": loss_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "score_tgt": score_tgt_meter.avg,
        "loss_tgsn_gate": loss_tgsn_gate_meter.avg,
        "loss_tgsn_sep": loss_tgsn_sep_meter.avg,
        "gate_target_mean": gate_target_meter.avg,
        "gate_bg_mean": gate_bg_meter.avg,
        "gate_separation": gate_sep_meter.avg,
        "sim_target_mean": sim_target_meter.avg,
        "sim_bg_mean": sim_bg_meter.avg,
        "sim_separation": sim_sep_meter.avg,
        "phase": phase,
    }


@torch.no_grad()
def validate_one_epoch(
    model,
    criterion,
    loader,
    device,
    cfg,
    epoch: int,
    total_epochs: int,
    preview_dir: str,
):
    model.eval()
    phase = get_training_phase(cfg, epoch)

    loss_meter = AverageMeter("loss")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_tgt_meter = AverageMeter("score_tgt")
    loss_tgsn_gate_meter = AverageMeter("loss_tgsn_gate")
    loss_tgsn_sep_meter = AverageMeter("loss_tgsn_sep")
    gate_target_meter = AverageMeter("gate_target_mean")
    gate_bg_meter = AverageMeter("gate_bg_mean")
    gate_sep_meter = AverageMeter("gate_separation")
    sim_target_meter = AverageMeter("sim_target_mean")
    sim_bg_meter = AverageMeter("sim_bg_mean")
    sim_sep_meter = AverageMeter("sim_separation")

    num_batches = len(loader)
    start_time = time.time()

    for batch_idx, batch in enumerate(loader, start=1):
        loss, stats, outputs, search_tensor, target_boxes = run_sequence_rollout(
            model=model,
            criterion=criterion,
            batch=batch,
            device=device,
            cfg=cfg,
            epoch=epoch,
            is_train=False,
        )

        if (loss is None) or bool(stats.get("skip_batch", False)):
            print(
                f"[Warning] Skip val batch epoch={epoch}, batch={batch_idx} | "
                f"reason={stats.get('skip_reason', 'unknown')}"
            )
            continue

        if not torch.isfinite(loss):
            continue

        loss_meter.update(stats["loss"], 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_tgt_meter.update(stats["score_tgt"], 1)
        loss_tgsn_gate_meter.update(stats["loss_tgsn_gate"], 1)
        loss_tgsn_sep_meter.update(stats["loss_tgsn_sep"], 1)
        gate_target_meter.update(stats["gate_target_mean"], 1)
        gate_bg_meter.update(stats["gate_bg_mean"], 1)
        gate_sep_meter.update(stats["gate_separation"], 1)
        sim_target_meter.update(stats["sim_target_mean"], 1)
        sim_bg_meter.update(stats["sim_bg_mean"], 1)
        sim_sep_meter.update(stats["sim_separation"], 1)

        eta = compute_eta(start_time, batch_idx, num_batches)

        print(
            f"[Valid][{phase}] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_tgt_meter.avg:.4f} | "
            f"TGSNGate {loss_tgsn_gate_meter.avg:.4f} | "
            f"TGSNSep {loss_tgsn_sep_meter.avg:.4f} | "
            f"GateTgt {gate_target_meter.avg:.4f} | "
            f"GateBg {gate_bg_meter.avg:.4f} | "
            f"GateSep {gate_sep_meter.avg:.4f} | "
            f"SimTgt {sim_target_meter.avg:.4f} | "
            f"SimBg {sim_bg_meter.avg:.4f} | "
            f"SimSep {sim_sep_meter.avg:.4f} | "
            f"ETA {eta}"
        )

        val_vis_interval = int(getattr(cfg.train, "mid_val_vis_interval", 500))
        do_val_vis = (
            outputs is not None
            and val_vis_interval > 0
            and (batch_idx == 1 or batch_idx % val_vis_interval == 0)
        )

        if do_val_vis:
            ensure_dir(preview_dir)

            vis_metrics = {
                "epoch": int(epoch),
                "batch": int(batch_idx),
                "num_batches": int(num_batches),
                "mode": "val",
                "phase": phase,
                "loss": float(stats["loss"]),
                "iou": float(stats["iou"]),
                "score_raw": float(stats["score"]),
                "score_tgt": float(stats["score_tgt"]),
                "tgsn_gate_loss": float(stats["loss_tgsn_gate"]),
                "tgsn_sep_loss": float(stats["loss_tgsn_sep"]),
                "gate_target_mean": float(stats["gate_target_mean"]),
                "gate_bg_mean": float(stats["gate_bg_mean"]),
                "gate_sep": float(stats["gate_separation"]),
                "sim_target_mean": float(stats["sim_target_mean"]),
                "sim_bg_mean": float(stats["sim_bg_mean"]),
                "sim_sep": float(stats["sim_separation"]),
            }

            save_path = os.path.join(
                preview_dir,
                f"val_epoch_{epoch:03d}_batch_{batch_idx:05d}.jpg",
            )
            title = f"Val Epoch {epoch:03d} Batch {batch_idx:05d} [{phase}]"
            draw_boxes_on_search_image(
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                pred_box_norm=sanitize_cxcywh_unit(outputs["pred_boxes"].detach().cpu())[0],
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
                metrics=vis_metrics,
            )

            probe_dir = os.path.join(
                preview_dir,
                f"val_tgsn_probe_epoch_{epoch:03d}_batch_{batch_idx:05d}",
            )
            save_tgsn_probe_visualization(
                outputs=outputs,
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                cfg=cfg,
                save_dir=probe_dir,
                prefix=f"val_e{epoch:03d}_b{batch_idx:05d}",
                extra_metrics=vis_metrics,
            )

    return {
        "loss": loss_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "score_tgt": score_tgt_meter.avg,
        "loss_tgsn_gate": loss_tgsn_gate_meter.avg,
        "loss_tgsn_sep": loss_tgsn_sep_meter.avg,
        "gate_target_mean": gate_target_meter.avg,
        "gate_bg_mean": gate_bg_meter.avg,
        "gate_separation": gate_sep_meter.avg,
        "sim_target_mean": sim_target_meter.avg,
        "sim_bg_mean": sim_bg_meter.avg,
        "sim_separation": sim_sep_meter.avg,
        "phase": phase,
    }


# =========================================================
# Main
# =========================================================

def main():
    cfg = get_config()

    # model switches
    cfg.model.use_tgsn = True
    cfg.model.use_sa_assm = False
    cfg.model.use_air = False
    cfg.model.use_tgsn_anchor = True

    # training schedule
    cfg.train.tgsn_only_epochs = int(getattr(cfg.train, "tgsn_only_epochs", 5))
    cfg.train.tgsn_warmup_epochs = int(getattr(cfg.train, "tgsn_warmup_epochs", 3))

    # stability / learning
    cfg.train.lr = min(float(getattr(cfg.train, "lr", 1e-4)), 2e-5)
    cfg.train.amp = False
    cfg.train.clip_grad = float(getattr(cfg.train, "clip_grad", 5.0))

    # TGSN-heavy supervision during phase 1
    cfg.loss.tgsn_gate_weight = max(float(getattr(cfg.loss, "tgsn_gate_weight", 1.0)), 1.0)
    cfg.loss.tgsn_sep_weight = max(float(getattr(cfg.loss, "tgsn_sep_weight", 5.0)), 5.0)
    cfg.loss.tgsn_gate_boost = max(float(getattr(cfg.loss, "tgsn_gate_boost", 5.0)), 5.0)
    cfg.loss.tgsn_pos_weight = max(float(getattr(cfg.loss, "tgsn_pos_weight", 2.0)), 2.0)

    # rollout stability
    cfg.train.rollout_box_blend_alpha = 0.30
    cfg.train.rollout_max_center_shift = 0.12
    cfg.train.rollout_min_scale = 0.85
    cfg.train.rollout_max_scale = 1.20
    cfg.train.size_loss_weight = 1.0
    cfg.train.aspect_loss_weight = 0.5
    cfg.train.temporal_box_smooth_weight = 0.2

    # --------------------------------------------------
    # Stage 1 논문용 규모 설정
    # --------------------------------------------------
    # 디버깅용 min(...) 제거
    cfg.train.batch_size = int(getattr(cfg.train, "batch_size", 4))
    cfg.train.num_workers = int(getattr(cfg.train, "num_workers", 4))
    cfg.train.prefetch_factor = int(getattr(cfg.train, "prefetch_factor", 2))

    # epoch당 충분한 샘플 수 사용
    cfg.data.samples_per_epoch = int(getattr(cfg.data, "samples_per_epoch", 20000))

    cfg.train.print_freq = 1

    # --------------------------------------------------
    # Mid-epoch visualization interval
    # --------------------------------------------------
    # Saves train/val box preview + TGSN gate/similarity overlays at:
    # batch 1, batch 500, batch 1000, ...
    cfg.train.mid_vis_interval = int(getattr(cfg.train, "mid_vis_interval", 500))
    cfg.train.mid_val_vis_interval = int(getattr(cfg.train, "mid_val_vis_interval", 500))

    set_seed(cfg.train.seed)

    device = get_device()
    print(f"[Device] {device}")

    exp_name = f"{cfg.train.exp_name}_tgsn_only_then_full"
    exp_dir = os.path.join(cfg.train.output_dir, exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    vis_dir = os.path.join(exp_dir, "visualizations")

    ensure_dir(exp_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)

    train_dataset = GOT10KTrackingDataset(
        cfg=cfg,
        split="train",
        transform=build_default_bbox_pair_transform(cfg, "train"),
        normalize=True,
    )
    val_dataset = GOT10KTrackingDataset(
        cfg=cfg,
        split="val",
        transform=None,
        normalize=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        pin_memory=cfg.train.pin_memory,
        drop_last=True,
        persistent_workers=cfg.train.num_workers > 0,
        prefetch_factor=cfg.train.prefetch_factor if cfg.train.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=cfg.train.pin_memory,
        drop_last=False,
        persistent_workers=cfg.train.num_workers > 0,
        prefetch_factor=cfg.train.prefetch_factor if cfg.train.num_workers > 0 else None,
    )

    model = build_smtrack_sair_from_config(cfg).to(device)
    criterion = build_tracking_loss_from_config(cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=(0.9, 0.999),
    )

    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        base_lr=cfg.train.lr,
        min_lr=cfg.train.min_lr,
        total_epochs=cfg.train.epochs,
        warmup_epochs=cfg.train.warmup_epochs,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.train.amp and device.type == "cuda"))
    history = init_empty_history()
    global_start_time = time.time()

    for epoch in range(1, cfg.train.epochs + 1):
        phase = get_training_phase(cfg, epoch)
        cfg.train.current_phase = phase

        print("\n" + "=" * 120)
        print(f"[Epoch {epoch:03d}/{cfg.train.epochs:03d}] START")
        print("=" * 120)

        train_mode_name = set_trainable_state_for_epoch(model, cfg, epoch)
        trainable_params, total_params = count_trainable_parameters(model)
        print(
            f"[Train Mode] {train_mode_name} | "
            f"phase={phase} | "
            f"tgsn_only_epochs={cfg.train.tgsn_only_epochs} | "
            f"trainable={trainable_params:,} / total={total_params:,}"
        )

        epoch_start = time.time()

        train_stats = train_one_epoch(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            loader=train_loader,
            device=device,
            cfg=cfg,
            epoch=epoch,
            total_epochs=cfg.train.epochs,
            preview_dir=vis_dir,
        )

        val_stats = validate_one_epoch(
            model=model,
            criterion=criterion,
            loader=val_loader,
            device=device,
            cfg=cfg,
            epoch=epoch,
            total_epochs=cfg.train.epochs,
            preview_dir=vis_dir,
        )

        scheduler.step()

        epoch_time = time.time() - epoch_start
        total_elapsed = time.time() - global_start_time
        remaining = (total_elapsed / max(epoch, 1)) * (cfg.train.epochs - epoch)

        history["train_loss"].append(train_stats["loss"])
        history["train_iou"].append(train_stats["iou"])
        history["train_score"].append(train_stats["score"])
        history["train_score_tgt"].append(train_stats["score_tgt"])
        history["train_loss_tgsn_gate"].append(train_stats["loss_tgsn_gate"])
        history["train_loss_tgsn_sep"].append(train_stats["loss_tgsn_sep"])
        history["train_gate_target_mean"].append(train_stats["gate_target_mean"])
        history["train_gate_bg_mean"].append(train_stats["gate_bg_mean"])
        history["train_gate_separation"].append(train_stats["gate_separation"])
        history["train_sim_target_mean"].append(train_stats["sim_target_mean"])
        history["train_sim_bg_mean"].append(train_stats["sim_bg_mean"])
        history["train_sim_separation"].append(train_stats["sim_separation"])

        history["val_loss"].append(val_stats["loss"])
        history["val_iou"].append(val_stats["iou"])
        history["val_score"].append(val_stats["score"])
        history["val_score_tgt"].append(val_stats["score_tgt"])
        history["val_loss_tgsn_gate"].append(val_stats["loss_tgsn_gate"])
        history["val_loss_tgsn_sep"].append(val_stats["loss_tgsn_sep"])
        history["val_gate_target_mean"].append(val_stats["gate_target_mean"])
        history["val_gate_bg_mean"].append(val_stats["gate_bg_mean"])
        history["val_gate_separation"].append(val_stats["gate_separation"])
        history["val_sim_target_mean"].append(val_stats["sim_target_mean"])
        history["val_sim_bg_mean"].append(val_stats["sim_bg_mean"])
        history["val_sim_separation"].append(val_stats["sim_separation"])

        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            history=history,
            save_path=os.path.join(ckpt_dir, "latest.pth"),
        )

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            history=history,
            save_path=os.path.join(
                ckpt_dir,
                f"epoch_{epoch:03d}_phase_{phase}_valIoU_{val_stats['iou']:.4f}_valLoss_{val_stats['loss']:.4f}.pth",
            ),
        )

        with open(os.path.join(exp_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print("-" * 120)
        print(
            f"[Epoch {epoch:03d}/{cfg.train.epochs:03d}] "
            f"Phase={phase} | "
            f"Time {format_time(epoch_time)} | "
            f"Total Elapsed {format_time(total_elapsed)} | "
            f"Remaining {format_time(remaining)}"
        )
        print(
            f"[Train] Loss {train_stats['loss']:.4f} | "
            f"IoU {train_stats['iou']:.4f} | "
            f"ScoreRaw {train_stats['score']:.4f} | "
            f"ScoreTgt {train_stats['score_tgt']:.4f} | "
            f"TGSNGate {train_stats['loss_tgsn_gate']:.4f} | "
            f"TGSNSep {train_stats['loss_tgsn_sep']:.4f} | "
            f"GateTgt {train_stats['gate_target_mean']:.4f} | "
            f"GateBg {train_stats['gate_bg_mean']:.4f} | "
            f"GateSep {train_stats['gate_separation']:.4f} | "
            f"SimTgt {train_stats['sim_target_mean']:.4f} | "
            f"SimBg {train_stats['sim_bg_mean']:.4f} | "
            f"SimSep {train_stats['sim_separation']:.4f}"
        )
        print(
            f"[Valid] Loss {val_stats['loss']:.4f} | "
            f"IoU {val_stats['iou']:.4f} | "
            f"ScoreRaw {val_stats['score']:.4f} | "
            f"ScoreTgt {val_stats['score_tgt']:.4f} | "
            f"TGSNGate {val_stats['loss_tgsn_gate']:.4f} | "
            f"TGSNSep {val_stats['loss_tgsn_sep']:.4f} | "
            f"GateTgt {val_stats['gate_target_mean']:.4f} | "
            f"GateBg {val_stats['gate_bg_mean']:.4f} | "
            f"GateSep {val_stats['gate_separation']:.4f} | "
            f"SimTgt {val_stats['sim_target_mean']:.4f} | "
            f"SimBg {val_stats['sim_bg_mean']:.4f} | "
            f"SimSep {val_stats['sim_separation']:.4f}"
        )
        print(f"[LR] {optimizer.param_groups[0]['lr']:.6e}")
        print("-" * 120)

    print("\nTraining completed.")


if __name__ == "__main__":
    main()