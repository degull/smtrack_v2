from __future__ import annotations

import json
import math
import os
import sys
import time
import random
from typing import Dict, List, Optional, Tuple, Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from configs.default import get_config
from datasets.tracking_dataset import GOT10KTrackingDataset
from losses.tracking_loss import build_tracking_loss_from_config
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.bbox_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy, matched_box_iou
from utils.misc import (
    AverageMeter,
    compute_eta,
    ensure_dir,
    format_time,
    get_device,
    set_seed,
)


# =========================================================
# Basic image / box utils
# =========================================================
def ensure_pil_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def open_image_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    img = ensure_pil_rgb(img)
    arr = np.array(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 4:
        arr = arr[:, :, :3]
    arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr)


def normalize_tensor(
    x: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x - mean_t) / std_t


def preprocess_crop_to_model_tensor(
    crop: Image.Image,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    device: torch.device,
) -> torch.Tensor:
    x = pil_to_tensor(crop)
    x = normalize_tensor(x, mean, std)
    return x.unsqueeze(0).to(device)


def xywh_to_xyxy_np(box: np.ndarray) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_xywh_np(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


def clip_box_xyxy_np(box: np.ndarray, w: int, h: int) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    x1 = np.clip(x1, 0, max(0, w - 1))
    y1 = np.clip(y1, 0, max(0, h - 1))
    x2 = np.clip(x2, 0, max(0, w - 1))
    y2 = np.clip(y2, 0, max(0, h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def sanitize_box_xywh(
    box_xywh: np.ndarray,
    img_w: int,
    img_h: int,
    min_size: float = 4.0,
) -> np.ndarray:
    box_xyxy = xywh_to_xyxy_np(box_xywh)
    box_xyxy = clip_box_xyxy_np(box_xyxy, img_w, img_h)
    box_xywh = xyxy_to_xywh_np(box_xyxy)

    x, y, w, h = box_xywh.astype(np.float32)
    w = max(float(w), min_size)
    h = max(float(h), min_size)
    x = np.clip(x, 0, max(0.0, img_w - w))
    y = np.clip(y, 0, max(0.0, img_h - h))
    return np.array([x, y, w, h], dtype=np.float32)


def box_center_xywh_np(box: np.ndarray) -> Tuple[float, float]:
    x, y, w, h = box.astype(np.float32)
    return float(x + 0.5 * w), float(y + 0.5 * h)


def cxcywh_norm_to_xyxy_pixel(box_cxcywh: torch.Tensor, size: int) -> np.ndarray:
    if isinstance(box_cxcywh, torch.Tensor):
        box_cxcywh = box_cxcywh.detach().float().cpu()
    box_xyxy = box_cxcywh_to_xyxy(box_cxcywh.unsqueeze(0)).squeeze(0) * float(size)
    return box_xyxy.numpy().astype(np.float32)


def sample_target(
    image: Image.Image,
    bbox_xywh: np.ndarray,
    search_area_factor: float,
    output_size: int,
) -> Tuple[Image.Image, Dict[str, float]]:
    image = ensure_pil_rgb(image)
    img_w, img_h = image.size
    x, y, w, h = bbox_xywh.astype(np.float32)

    cx = x + 0.5 * w
    cy = y + 0.5 * h

    crop_size = float(np.sqrt(max(w * h, 1.0)) * search_area_factor)
    crop_size = max(crop_size, 2.0)

    x1 = cx - crop_size / 2.0
    y1 = cy - crop_size / 2.0
    x2 = cx + crop_size / 2.0
    y2 = cy + crop_size / 2.0

    left_pad = int(max(0.0, -x1))
    top_pad = int(max(0.0, -y1))
    right_pad = int(max(0.0, x2 - img_w))
    bottom_pad = int(max(0.0, y2 - img_h))

    if left_pad > 0 or top_pad > 0 or right_pad > 0 or bottom_pad > 0:
        img_np = np.array(image, dtype=np.uint8)
        if img_np.ndim == 2:
            img_np = np.stack([img_np, img_np, img_np], axis=-1)
        elif img_np.ndim == 3 and img_np.shape[2] == 4:
            img_np = img_np[:, :, :3]
        elif img_np.ndim == 3 and img_np.shape[2] == 1:
            img_np = np.repeat(img_np, 3, axis=2)

        avg_chans = tuple(np.mean(img_np, axis=(0, 1)).astype(np.uint8).tolist())
        padded = np.zeros(
            (img_h + top_pad + bottom_pad, img_w + left_pad + right_pad, 3),
            dtype=np.uint8,
        )
        padded[:] = avg_chans
        padded[top_pad:top_pad + img_h, left_pad:left_pad + img_w] = img_np
        image_pad = Image.fromarray(padded, mode="RGB")
    else:
        image_pad = image

    x1_pad = x1 + left_pad
    y1_pad = y1 + top_pad
    x2_pad = x2 + left_pad
    y2_pad = y2 + top_pad

    crop = image_pad.crop(
        (
            int(round(x1_pad)),
            int(round(y1_pad)),
            int(round(x2_pad)),
            int(round(y2_pad)),
        )
    )
    crop = ensure_pil_rgb(crop)
    crop = crop.resize((output_size, output_size), Image.BILINEAR)

    crop_info = {
        "crop_x1": float(x1),
        "crop_y1": float(y1),
        "crop_x2": float(x2),
        "crop_y2": float(y2),
        "crop_size": float(crop_size),
        "left_pad": float(left_pad),
        "top_pad": float(top_pad),
        "right_pad": float(right_pad),
        "bottom_pad": float(bottom_pad),
        "orig_w": float(img_w),
        "orig_h": float(img_h),
    }
    return crop, crop_info


def map_pred_box_to_original(
    pred_box_norm_cxcywh: torch.Tensor,
    crop_info: Dict[str, float],
    crop_size_out: int,
) -> np.ndarray:
    pred_crop_xyxy = cxcywh_norm_to_xyxy_pixel(pred_box_norm_cxcywh, crop_size_out)

    crop_x1 = float(crop_info["crop_x1"])
    crop_y1 = float(crop_info["crop_y1"])
    crop_x2 = float(crop_info["crop_x2"])
    crop_y2 = float(crop_info["crop_y2"])
    orig_w = int(crop_info["orig_w"])
    orig_h = int(crop_info["orig_h"])

    crop_w = max(float(crop_x2 - crop_x1), 1e-6)
    crop_h = max(float(crop_y2 - crop_y1), 1e-6)

    scale_x = float(crop_w / crop_size_out)
    scale_y = float(crop_h / crop_size_out)

    x1 = float(crop_x1 + float(pred_crop_xyxy[0]) * scale_x)
    y1 = float(crop_y1 + float(pred_crop_xyxy[1]) * scale_y)
    x2 = float(crop_x1 + float(pred_crop_xyxy[2]) * scale_x)
    y2 = float(crop_y1 + float(pred_crop_xyxy[3]) * scale_y)

    box_xyxy = np.array([x1, y1, x2, y2], dtype=np.float32)
    box_xyxy = clip_box_xyxy_np(box_xyxy, orig_w, orig_h)
    return xyxy_to_xywh_np(box_xyxy)


def box_xywh_to_crop_cxcywh_norm(
    box_xywh: np.ndarray,
    crop_info: Dict[str, float],
) -> np.ndarray:
    crop_x1 = crop_info["crop_x1"]
    crop_y1 = crop_info["crop_y1"]
    crop_size = max(float(crop_info["crop_size"]), 1e-6)

    x, y, w, h = box_xywh.astype(np.float32)
    cx = x + 0.5 * w
    cy = y + 0.5 * h

    cx_norm = (cx - crop_x1) / crop_size
    cy_norm = (cy - crop_y1) / crop_size
    w_norm = w / crop_size
    h_norm = h / crop_size

    out = np.array([cx_norm, cy_norm, w_norm, h_norm], dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def box_xywh_to_image_cxcywh_norm(box_xywh: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    x, y, w, h = box_xywh.astype(np.float32)
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    out = np.array([cx / img_w, cy / img_h, w / img_w, h / img_h], dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def clamp_box_size_relative(
    box_xywh: np.ndarray,
    ref_box_xywh: np.ndarray,
    min_scale: float,
    max_scale: float,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    _, _, prev_w, prev_h = ref_box_xywh.astype(np.float32)
    prev_w = max(prev_w, 1.0)
    prev_h = max(prev_h, 1.0)

    cx, cy = box_center_xywh_np(box_xywh)

    min_w = prev_w * min_scale
    max_w = prev_w * max_scale
    min_h = prev_h * min_scale
    max_h = prev_h * max_scale

    w = float(np.clip(box_xywh[2], min_w, max_w))
    h = float(np.clip(box_xywh[3], min_h, max_h))

    x = cx - 0.5 * w
    y = cy - 0.5 * h
    out = np.array([x, y, w, h], dtype=np.float32)
    return sanitize_box_xywh(out, img_w, img_h)


def blend_boxes_xywh(prev_box: np.ndarray, new_box: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return (1.0 - alpha) * prev_box.astype(np.float32) + alpha * new_box.astype(np.float32)


def compute_motion_and_scale(
    pred_box_xywh: np.ndarray,
    prev_box_xywh: np.ndarray,
    crop_info: Dict[str, float],
) -> Dict[str, float]:
    pred_cx, pred_cy = box_center_xywh_np(pred_box_xywh)
    prev_cx, prev_cy = box_center_xywh_np(prev_box_xywh)

    prev_w = max(float(prev_box_xywh[2]), 1.0)
    prev_h = max(float(prev_box_xywh[3]), 1.0)
    pred_w = max(float(pred_box_xywh[2]), 1.0)
    pred_h = max(float(pred_box_xywh[3]), 1.0)

    center_shift = math.sqrt((pred_cx - prev_cx) ** 2 + (pred_cy - prev_cy) ** 2)
    scale_change_w = max(pred_w / prev_w, prev_w / pred_w)
    scale_change_h = max(pred_h / prev_h, prev_h / pred_h)
    scale_change = max(scale_change_w, scale_change_h)

    return {
        "center_shift": float(center_shift),
        "scale_change": float(scale_change),
        "crop_size": float(crop_info["crop_size"]),
    }


def compute_allowed_shift(
    prev_box_xywh: np.ndarray,
    crop_info: Dict[str, float],
    max_center_shift_ratio: float,
    max_center_shift_pixels: float,
) -> float:
    prev_w = max(float(prev_box_xywh[2]), 1.0)
    prev_h = max(float(prev_box_xywh[3]), 1.0)
    obj_scale = math.sqrt(prev_w * prev_h)

    allowed_by_obj = obj_scale * float(max_center_shift_ratio)
    allowed_by_crop = float(crop_info["crop_size"]) * 0.20
    allowed = max(12.0, allowed_by_obj)
    allowed = min(allowed, allowed_by_crop, max_center_shift_pixels)
    return float(max(12.0, allowed))


def confidence_to_alpha(
    score: float,
    low: float,
    high: float,
    alpha_low: float,
    alpha_high: float,
) -> float:
    if score <= low:
        return float(alpha_low)
    if score >= high:
        return float(alpha_high)
    t = (score - low) / max(high - low, 1e-6)
    return float(alpha_low + t * (alpha_high - alpha_low))


def soft_motion_penalty(
    center_shift: float,
    allowed_shift: float,
    scale_change: float,
    max_scale_change: float,
) -> float:
    shift_ratio = center_shift / max(allowed_shift, 1e-6)
    shift_penalty = 1.0 / (1.0 + max(0.0, shift_ratio - 1.0) * 2.0)

    scale_ratio = scale_change / max(max_scale_change, 1e-6)
    scale_penalty = 1.0 / (1.0 + max(0.0, scale_ratio - 1.0) * 2.0)

    return float(np.clip(shift_penalty * scale_penalty, 0.05, 1.0))


# =========================================================
# Visualization / metrics
# =========================================================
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
    if x.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got {list(x.shape)}")
    c, _, _ = x.shape
    if c == 1:
        x = x.repeat(3, 1, 1)
    elif c >= 4:
        x = x[:3]
    elif c != 3:
        raise ValueError(f"Unsupported channel count: {c}")
    x = (x * 255.0).round().byte()
    x = x.permute(1, 2, 0).numpy()
    return Image.fromarray(x, mode="RGB")


def cxcywh_norm_to_xyxy_pixel_torch(box: torch.Tensor, size: int) -> torch.Tensor:
    box = box.unsqueeze(0)
    box_xyxy = box_cxcywh_to_xyxy(box) * size
    return box_xyxy.squeeze(0)


def draw_boxes_on_search_image(
    search_tensor: torch.Tensor,
    gt_box_norm: torch.Tensor,
    pred_box_norm: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    save_path: str,
    title_text: str = "",
) -> None:
    img = denormalize_image_tensor(search_tensor, mean, std)
    img_pil = tensor_to_pil_image(img).convert("RGB")
    draw = ImageDraw.Draw(img_pil)

    size = img_pil.size[0]
    gt_xyxy = cxcywh_norm_to_xyxy_pixel_torch(gt_box_norm.detach().cpu(), size)
    pred_xyxy = cxcywh_norm_to_xyxy_pixel_torch(pred_box_norm.detach().cpu(), size)

    draw.rectangle([float(v) for v in gt_xyxy.tolist()], outline=(0, 255, 0), width=3)
    draw.rectangle([float(v) for v in pred_xyxy.tolist()], outline=(255, 0, 0), width=3)

    if title_text:
        draw.text((5, 5), title_text, fill=(255, 255, 0))
    img_pil.save(save_path)


def compute_batch_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
    target_xyxy = box_cxcywh_to_xyxy(target_boxes)
    iou = matched_box_iou(pred_xyxy, target_xyxy)
    return iou.clamp(0.0, 1.0)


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
    return quality


def bbox_center_and_size(boxes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    centers = boxes[..., :2]
    sizes = boxes[..., 2:]
    return centers, sizes


def compute_temporal_smoothness_loss(
    pred_box_seq: torch.Tensor,
    valid_seq: Optional[torch.Tensor],
    center_weight: float = 1.0,
    size_weight: float = 0.25,
) -> torch.Tensor:
    if pred_box_seq.size(1) <= 1:
        return pred_box_seq.new_zeros(())

    centers, sizes = bbox_center_and_size(pred_box_seq)
    center_diff = (centers[:, 1:] - centers[:, :-1]).abs().sum(dim=-1)
    size_diff = (sizes[:, 1:] - sizes[:, :-1]).abs().sum(dim=-1)

    loss = center_weight * center_diff + size_weight * size_diff
    if valid_seq is not None:
        if valid_seq.ndim == 3:
            valid_seq = valid_seq.squeeze(-1)
        valid_pair = valid_seq[:, 1:] * valid_seq[:, :-1]
        denom = valid_pair.sum().clamp_min(1.0)
        return (loss * valid_pair).sum() / denom
    return loss.mean()


# =========================================================
# Config helpers
# =========================================================
def cfg_attr(cfg, path: str, default: Any):
    cur = cfg
    for key in path.split("."):
        if hasattr(cur, key):
            cur = getattr(cur, key)
        else:
            return default
    return cur


def get_num_workers(cfg) -> int:
    return int(getattr(cfg.train, "num_workers", 4))


def get_num_templates(cfg) -> int:
    return int(getattr(cfg.data, "num_templates", 1))


def get_use_temporal_loss(cfg) -> bool:
    return bool(getattr(cfg.train, "use_temporal_loss", False))


def get_temporal_loss_weight(cfg) -> float:
    return float(getattr(cfg.train, "temporal_loss_weight", 0.0))


def get_temporal_center_weight(cfg) -> float:
    return float(getattr(cfg.train, "temporal_center_weight", 1.0))


def get_temporal_size_weight(cfg) -> float:
    return float(getattr(cfg.train, "temporal_size_weight", 0.25))


def get_use_online_validation(cfg) -> bool:
    return bool(getattr(cfg.train, "use_online_validation", False))


def get_online_val_freq(cfg) -> int:
    return int(getattr(cfg.train, "online_val_freq", 1))


def get_online_val_max_sequences(cfg) -> int:
    return int(getattr(cfg.train, "online_val_max_sequences", 50))


def get_drift_iou_threshold(cfg) -> float:
    return float(getattr(cfg.train, "drift_iou_threshold", 0.2))


def get_drift_patience(cfg) -> int:
    return int(getattr(cfg.train, "drift_patience", 3))


def get_use_state_stability(cfg) -> bool:
    return bool(getattr(cfg.train, "use_state_stability", True))


def get_state_clip_value(cfg) -> float:
    return float(getattr(cfg.train, "state_clip_value", 10.0))


def get_state_norm_clip_value(cfg) -> float:
    return float(getattr(cfg.train, "state_norm_clip_value", 200.0))


def get_state_reset_threshold(cfg) -> float:
    return float(getattr(cfg.train, "state_reset_threshold", 1000.0))


def get_state_stability_eps(cfg) -> float:
    return float(getattr(cfg.train, "state_stability_eps", 1e-6))


def get_skip_nonfinite_outputs(cfg) -> bool:
    return bool(getattr(cfg.train, "skip_nonfinite_outputs", True))


def get_use_teacher_force_schedule(cfg) -> bool:
    return bool(getattr(cfg.train, "use_teacher_force_schedule", True))


def get_teacher_force_prob(cfg) -> float:
    return float(getattr(cfg.train, "teacher_force_prob", 0.3))


def get_teacher_force_prob_for_epoch(cfg, epoch: int) -> float:
    if not get_use_teacher_force_schedule(cfg):
        return get_teacher_force_prob(cfg)

    p_start = float(getattr(cfg.train, "teacher_force_prob_start", 0.3))
    p_mid = float(getattr(cfg.train, "teacher_force_prob_mid", 0.1))
    p_end = float(getattr(cfg.train, "teacher_force_prob_end", 0.0))
    mid_epoch = int(getattr(cfg.train, "teacher_force_mid_epoch", 30))
    end_epoch = int(getattr(cfg.train, "teacher_force_end_epoch", 60))

    if epoch <= mid_epoch:
        return p_start
    if epoch <= end_epoch:
        return p_mid
    return p_end


def get_final_box_aux_weight(cfg) -> float:
    return float(getattr(cfg.train, "final_box_aux_weight", 0.5))


def build_temporal_weights(seq_len: int, cfg, device: torch.device) -> torch.Tensor:
    mode = str(getattr(cfg.train, "temporal_loss_type", "weighted")).lower()
    raw = tuple(getattr(cfg.train, "temporal_loss_weights", (0.2, 0.3, 0.5)))

    if mode == "mean":
        w = torch.ones(seq_len, device=device, dtype=torch.float32)
        return w / w.sum().clamp_min(1e-6)

    if len(raw) == seq_len:
        w = torch.tensor(raw, device=device, dtype=torch.float32)
        return w / w.sum().clamp_min(1e-6)

    w = torch.arange(1, seq_len + 1, device=device, dtype=torch.float32)
    return w / w.sum().clamp_min(1e-6)


# =========================================================
# State handling
# =========================================================
def detach_state_list(h_prev_list):
    if h_prev_list is None:
        return None
    if isinstance(h_prev_list, (list, tuple)):
        out = []
        for x in h_prev_list:
            out.append(x.detach() if torch.is_tensor(x) else x)
        return out
    if torch.is_tensor(h_prev_list):
        return h_prev_list.detach()
    return h_prev_list


def extract_state_list_from_outputs(outputs: Dict[str, torch.Tensor]):
    possible_keys = [
        "h_prev_list",
        "h_next_list",
        "state_list",
        "states",
        "hidden_states",
        "memory",
        "memories",
    ]
    for k in possible_keys:
        if k in outputs:
            return outputs[k]
    return None


def compute_state_norm(h_prev_list) -> float:
    if h_prev_list is None:
        return 0.0
    vals = []
    if isinstance(h_prev_list, (list, tuple)):
        for x in h_prev_list:
            if torch.is_tensor(x):
                vals.append(x.detach().float().norm().item())
    elif torch.is_tensor(h_prev_list):
        vals.append(h_prev_list.detach().float().norm().item())
    return float(sum(vals) / max(len(vals), 1)) if len(vals) > 0 else 0.0


def is_state_list_finite(h_prev_list) -> bool:
    if h_prev_list is None:
        return True
    if isinstance(h_prev_list, (list, tuple)):
        for x in h_prev_list:
            if torch.is_tensor(x) and not torch.isfinite(x).all():
                return False
        return True
    if torch.is_tensor(h_prev_list):
        return bool(torch.isfinite(h_prev_list).all())
    return True


def stabilize_state_tensor(
    x: torch.Tensor,
    clip_value: float,
    norm_clip_value: float,
    eps: float,
) -> torch.Tensor:
    x = torch.clamp(x, min=-clip_value, max=clip_value)
    flat = x.flatten(start_dim=1)
    norms = torch.norm(flat, dim=1, keepdim=True).clamp_min(eps)
    scale = torch.clamp(norm_clip_value / norms, max=1.0)
    flat = flat * scale
    return flat.view_as(x)


def stabilize_state_list(h_prev_list, cfg):
    if h_prev_list is None:
        return None
    if not get_use_state_stability(cfg):
        return h_prev_list

    clip_value = get_state_clip_value(cfg)
    norm_clip_value = get_state_norm_clip_value(cfg)
    eps = get_state_stability_eps(cfg)

    if isinstance(h_prev_list, (list, tuple)):
        out = []
        for x in h_prev_list:
            if torch.is_tensor(x):
                if not torch.isfinite(x).all():
                    return None
                out.append(stabilize_state_tensor(x, clip_value, norm_clip_value, eps))
            else:
                out.append(x)
        return out

    if torch.is_tensor(h_prev_list):
        if not torch.isfinite(h_prev_list).all():
            return None
        return stabilize_state_tensor(h_prev_list, clip_value, norm_clip_value, eps)

    return h_prev_list


def maybe_reset_state_list(h_prev_list, cfg):
    if h_prev_list is None:
        return None
    if not is_state_list_finite(h_prev_list):
        return None
    if compute_state_norm(h_prev_list) > get_state_reset_threshold(cfg):
        return None
    return h_prev_list


# =========================================================
# Template helpers
# =========================================================
def template_tensor_to_memory_list(template: torch.Tensor) -> List[torch.Tensor]:
    if template.dim() == 3:
        return [template.unsqueeze(0)]
    if template.dim() == 4:
        return [template[i].unsqueeze(0) for i in range(template.shape[0])]
    raise ValueError(f"template must be [C,H,W] or [T,C,H,W], got {list(template.shape)}")


def template_memory_to_input(template_memory: List[torch.Tensor]) -> torch.Tensor:
    if len(template_memory) == 1:
        return template_memory[0]
    return torch.stack([x.squeeze(0) for x in template_memory], dim=0).unsqueeze(0)


def update_template_memory(
    template_memory: List[torch.Tensor],
    new_template: torch.Tensor,
    max_templates: int,
    keep_initial_template: bool,
) -> List[torch.Tensor]:
    if max_templates <= 1:
        return [new_template]

    if keep_initial_template and len(template_memory) > 0:
        initial_template = template_memory[0]
        dynamic_templates = template_memory[1:] + [new_template]
        dynamic_templates = dynamic_templates[-(max_templates - 1):]
        return [initial_template] + dynamic_templates

    updated = template_memory + [new_template]
    return updated[-max_templates:]


# =========================================================
# Train/infer-consistent rollout
# =========================================================
def split_paths(path_blob: Any) -> List[str]:
    if isinstance(path_blob, str):
        return [x for x in path_blob.split("\n") if x.strip() != ""]
    if isinstance(path_blob, (list, tuple)):
        return [str(x) for x in path_blob]
    raise TypeError(f"Unsupported search_image_paths type: {type(path_blob)}")


def build_target_box_norm_in_crop(gt_box_xywh: np.ndarray, crop_info: Dict[str, float]) -> np.ndarray:
    crop_x1 = crop_info["crop_x1"]
    crop_y1 = crop_info["crop_y1"]
    crop_size = max(float(crop_info["crop_size"]), 1e-6)

    x, y, w, h = gt_box_xywh.astype(np.float32)
    cx = x + 0.5 * w
    cy = y + 0.5 * h

    cx_norm = (cx - crop_x1) / crop_size
    cy_norm = (cy - crop_y1) / crop_size
    w_norm = w / crop_size
    h_norm = h / crop_size
    return np.clip(np.array([cx_norm, cy_norm, w_norm, h_norm], dtype=np.float32), 0.0, 1.0)


def final_box_aux_loss(
    final_box_xywh: np.ndarray,
    gt_box_xywh: np.ndarray,
    img_w: int,
    img_h: int,
    device: torch.device,
) -> torch.Tensor:
    pred = torch.tensor(
        box_xywh_to_image_cxcywh_norm(final_box_xywh, img_w, img_h),
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    tgt = torch.tensor(
        box_xywh_to_image_cxcywh_norm(gt_box_xywh, img_w, img_h),
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    return F.smooth_l1_loss(pred, tgt)


def get_infer_train_params(cfg) -> Dict[str, float]:
    return {
        "base_search_factor": float(cfg_attr(cfg, "test.search_factor", cfg.data.search_factor)),
        "min_search_factor": float(cfg_attr(cfg, "test.min_search_factor", cfg.data.search_factor)),
        "max_search_factor": float(cfg_attr(cfg, "test.max_search_factor", cfg.data.search_factor * 1.5)),
        "score_threshold": float(cfg_attr(cfg, "test.accept_score_threshold", 0.5)),
        "emergency_score_threshold": float(cfg_attr(cfg, "test.emergency_score_threshold", 0.15)),
        "template_update_score_threshold": float(cfg_attr(cfg, "test.template_update_score_threshold", 0.6)),
        "reject_edge_sticky": bool(cfg_attr(cfg, "test.reject_edge_sticky", True)),
        "reject_edge_score_threshold": float(cfg_attr(cfg, "test.reject_edge_score_threshold", 0.3)),
        "max_center_shift_ratio": float(cfg_attr(cfg, "test.max_center_shift_ratio", 2.0)),
        "max_center_shift_pixels": float(cfg_attr(cfg, "test.max_center_shift_pixels", 80.0)),
        "max_scale_change": float(cfg_attr(cfg, "test.max_scale_change", 2.0)),
        "smooth_alpha": float(cfg_attr(cfg, "test.smooth_alpha", 0.6)),
        "size_clamp_min_scale": float(cfg_attr(cfg, "test.size_clamp_min_scale", 0.5)),
        "size_clamp_max_scale": float(cfg_attr(cfg, "test.size_clamp_max_scale", 2.0)),
        "template_update_interval": int(cfg_attr(cfg, "test.template_update_interval", 3)),
        "reject_recovery_search_gain": float(cfg_attr(cfg, "test.reject_recovery_search_gain", 1.1)),
        "max_reject_streak_for_reset": int(cfg_attr(cfg, "test.max_reject_streak_for_reset", 3)),
        "use_confidence_weighted_update": bool(cfg_attr(cfg, "test.use_confidence_weighted_update", True)),
        "confidence_low": float(cfg_attr(cfg, "test.confidence_low", 0.2)),
        "confidence_high": float(cfg_attr(cfg, "test.confidence_high", 0.8)),
        "alpha_low": float(cfg_attr(cfg, "test.alpha_low", 0.15)),
        "alpha_high": float(cfg_attr(cfg, "test.alpha_high", 0.85)),
    }


def run_one_sequence_rollout(
    model,
    criterion,
    template: torch.Tensor,
    init_box_xywh: torch.Tensor,
    search_image_paths: List[str],
    gt_box_seq: torch.Tensor,
    valid_seq: torch.Tensor,
    cfg,
    device: torch.device,
    epoch: int,
    is_train: bool,
):
    params = get_infer_train_params(cfg)

    max_templates = get_num_templates(cfg)
    keep_initial_template = bool(getattr(cfg.train, "keep_initial_template", True))
    teacher_force_prob = get_teacher_force_prob_for_epoch(cfg, epoch)
    final_aux_weight = get_final_box_aux_weight(cfg)

    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)

    template_memory = template_tensor_to_memory_list(template.detach().cpu())
    current_box_xywh = init_box_xywh.detach().cpu().numpy().astype(np.float32)
    h_prev_list = None

    seq_weights = build_temporal_weights(len(search_image_paths), cfg, device=device)

    step_losses = []
    step_cls = []
    step_l1 = []
    step_giou = []
    step_ious = []
    step_scores = []
    step_score_targets = []
    step_final_aux = []
    pred_box_seq = []

    final_outputs = None
    final_target_boxes = None
    final_search_tensor_for_vis = None

    reject_streak = 0
    accept_streak = 0
    prev_h_prev_list = None

    for t, img_path in enumerate(search_image_paths):
        h_prev_list = maybe_reset_state_list(h_prev_list, cfg)
        h_prev_list = stabilize_state_list(h_prev_list, cfg)
        prev_h_prev_list = h_prev_list

        img = open_image_rgb(img_path)
        img_w, img_h = img.size
        gt_box_xywh = gt_box_seq[t].detach().cpu().numpy().astype(np.float32)

        adaptive_search_factor = params["base_search_factor"]
        if reject_streak > 0:
            adaptive_search_factor = min(
                params["max_search_factor"],
                params["base_search_factor"] * (params["reject_recovery_search_gain"] ** min(reject_streak, 6)),
            )
        elif accept_streak >= 3:
            adaptive_search_factor = max(
                params["min_search_factor"],
                params["base_search_factor"] * 0.95,
            )

        search_crop, crop_info = sample_target(
            img,
            current_box_xywh,
            search_area_factor=adaptive_search_factor,
            output_size=cfg.model.search_size,
        )
        search_t = preprocess_crop_to_model_tensor(search_crop, mean, std, device=device)
        final_search_tensor_for_vis = search_t.detach().squeeze(0).cpu()

        template_input_t = template_memory_to_input(template_memory).to(device)

        prev_box_crop_norm_np = box_xywh_to_crop_cxcywh_norm(current_box_xywh, crop_info)
        prev_box_crop_norm = torch.from_numpy(prev_box_crop_norm_np).unsqueeze(0).to(device=device, dtype=torch.float32)

        outputs = model(
            template=template_input_t,
            search=search_t,
            h_prev_list=h_prev_list,
            prev_box=prev_box_crop_norm,
            return_aux=False,
        )

        pred_boxes_t = outputs["pred_boxes"]
        pred_scores_t = outputs["pred_scores"]

        if get_skip_nonfinite_outputs(cfg):
            if (not torch.isfinite(pred_boxes_t).all()) or (not torch.isfinite(pred_scores_t).all()):
                return None, None, None, None, {
                    "skip_batch": True,
                    "skip_reason": "nonfinite_model_outputs",
                }

        target_box_norm_np = build_target_box_norm_in_crop(gt_box_xywh, crop_info)
        target_boxes_t = torch.from_numpy(target_box_norm_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        valid_mask_t = valid_seq[t].view(1, -1).to(device)

        target_scores_t = build_quality_targets(
            pred_boxes=pred_boxes_t,
            target_boxes=target_boxes_t,
            valid_mask=valid_mask_t,
        )

        raw_loss_t, loss_dict_t = criterion(
            pred_boxes=pred_boxes_t,
            pred_scores=pred_scores_t,
            target_boxes=target_boxes_t,
            target_scores=target_scores_t,
            return_aux=True,
        )

        pred_box_norm = pred_boxes_t[0]
        pred_score = pred_scores_t[0].sigmoid().item()

        raw_pred_box_xywh = map_pred_box_to_original(
            pred_box_norm_cxcywh=pred_box_norm,
            crop_info=crop_info,
            crop_size_out=cfg.model.search_size,
        )
        raw_pred_box_xywh = sanitize_box_xywh(raw_pred_box_xywh, img_w, img_h)

        motion_scale = compute_motion_and_scale(
            pred_box_xywh=raw_pred_box_xywh,
            prev_box_xywh=current_box_xywh,
            crop_info=crop_info,
        )
        allowed_shift = compute_allowed_shift(
            prev_box_xywh=current_box_xywh,
            crop_info=crop_info,
            max_center_shift_ratio=params["max_center_shift_ratio"],
            max_center_shift_pixels=params["max_center_shift_pixels"],
        )

        hard_reject = False
        if pred_score < params["emergency_score_threshold"]:
            hard_reject = True
        elif reject_streak >= params["max_reject_streak_for_reset"] and pred_score < params["score_threshold"]:
            hard_reject = True

        if hard_reject:
            reject_streak += 1
            accept_streak = 0
            final_box_xywh = current_box_xywh.copy()
            h_prev_list = prev_h_prev_list
        else:
            base_alpha = params["smooth_alpha"]
            if params["use_confidence_weighted_update"]:
                base_alpha = confidence_to_alpha(
                    score=pred_score,
                    low=params["confidence_low"],
                    high=params["confidence_high"],
                    alpha_low=params["alpha_low"],
                    alpha_high=params["alpha_high"],
                )

            motion_penalty = soft_motion_penalty(
                center_shift=motion_scale["center_shift"],
                allowed_shift=allowed_shift,
                scale_change=motion_scale["scale_change"],
                max_scale_change=params["max_scale_change"],
            )

            update_alpha = float(np.clip(base_alpha * motion_penalty, 0.05, 0.95))

            candidate_box_xywh = clamp_box_size_relative(
                box_xywh=raw_pred_box_xywh,
                ref_box_xywh=current_box_xywh,
                min_scale=params["size_clamp_min_scale"],
                max_scale=params["size_clamp_max_scale"],
                img_w=img_w,
                img_h=img_h,
            )
            candidate_box_xywh = sanitize_box_xywh(candidate_box_xywh, img_w, img_h)

            final_box_xywh = blend_boxes_xywh(current_box_xywh, candidate_box_xywh, update_alpha)
            final_box_xywh = sanitize_box_xywh(final_box_xywh, img_w, img_h)

            if pred_score >= params["score_threshold"]:
                accept_streak += 1
                reject_streak = 0
                h_prev_list = outputs["h_next_list"]
            else:
                accept_streak = 0
                reject_streak += 1
                h_prev_list = prev_h_prev_list

        aux_final_loss_t = final_box_aux_loss(
            final_box_xywh=final_box_xywh,
            gt_box_xywh=gt_box_xywh,
            img_w=img_w,
            img_h=img_h,
            device=device,
        )

        total_loss_t = raw_loss_t + final_aux_weight * aux_final_loss_t
        if not torch.isfinite(total_loss_t):
            return None, None, None, None, {
                "skip_batch": True,
                "skip_reason": "nonfinite_loss",
            }

        step_losses.append(total_loss_t)
        step_cls.append(loss_dict_t["loss_cls"])
        step_l1.append(loss_dict_t["loss_l1"])
        step_giou.append(loss_dict_t["loss_giou"])
        step_final_aux.append(aux_final_loss_t)

        with torch.no_grad():
            step_ious.append(compute_batch_iou(pred_boxes_t.detach(), target_boxes_t.detach()).mean())
            step_scores.append(pred_scores_t.detach().sigmoid().mean())
            step_score_targets.append(target_scores_t.detach().mean())

        pred_box_seq.append(pred_boxes_t)
        current_box_xywh = final_box_xywh.copy()

        do_template_update = (
            pred_score >= params["template_update_score_threshold"]
            and reject_streak == 0
            and params["template_update_interval"] > 0
            and ((t + 1) % params["template_update_interval"] == 0)
        )
        if do_template_update:
            use_teacher_force_box = is_train and (random.random() < teacher_force_prob)
            template_box_xywh = gt_box_xywh.copy() if use_teacher_force_box else current_box_xywh.copy()
            new_template_crop, _ = sample_target(
                img,
                template_box_xywh,
                search_area_factor=cfg.data.template_factor,
                output_size=cfg.model.template_size,
            )
            new_template_t = preprocess_crop_to_model_tensor(
                new_template_crop,
                mean,
                std,
                device=torch.device("cpu"),
            )
            template_memory = update_template_memory(
                template_memory=template_memory,
                new_template=new_template_t,
                max_templates=max_templates,
                keep_initial_template=keep_initial_template,
            )

        if h_prev_list is not None:
            h_prev_list = stabilize_state_list(h_prev_list, cfg)
            h_prev_list = maybe_reset_state_list(h_prev_list, cfg)

        final_outputs = outputs
        final_target_boxes = target_boxes_t

    weighted_loss = torch.stack(step_losses) * seq_weights
    total_loss = weighted_loss.sum()

    agg_loss_dict = {
        "loss_cls": (torch.stack(step_cls) * seq_weights).sum(),
        "loss_l1": (torch.stack(step_l1) * seq_weights).sum(),
        "loss_giou": (torch.stack(step_giou) * seq_weights).sum(),
        "loss_final_aux": (torch.stack(step_final_aux) * seq_weights).sum(),
    }

    temporal_loss = torch.tensor(0.0, device=device)
    if get_use_temporal_loss(cfg) and len(pred_box_seq) > 1:
        pred_box_seq_t = torch.stack(pred_box_seq, dim=1)
        temporal_loss = compute_temporal_smoothness_loss(
            pred_box_seq=pred_box_seq_t,
            valid_seq=valid_seq.unsqueeze(0).to(device),
            center_weight=get_temporal_center_weight(cfg),
            size_weight=get_temporal_size_weight(cfg),
        )
        total_loss = total_loss + get_temporal_loss_weight(cfg) * temporal_loss

    stats = {
        "iou": float((torch.stack(step_ious) * seq_weights).sum().item()),
        "score": float((torch.stack(step_scores) * seq_weights).sum().item()),
        "score_tgt": float((torch.stack(step_score_targets) * seq_weights).sum().item()),
        "seq_len": len(search_image_paths),
        "state_norm": compute_state_norm(h_prev_list),
        "teacher_force_prob": float(teacher_force_prob),
        "temporal_loss": float(temporal_loss.item()),
        "final_search_tensor_for_vis": final_search_tensor_for_vis,
        "skip_batch": False,
    }

    return total_loss, agg_loss_dict, final_outputs, final_target_boxes, stats


def parse_temporal_batch(batch: Dict[str, Any], cfg):
    template = batch["template"]
    init_box_xywh = batch["init_box_xywh"].float()
    gt_seq = batch["search_gt_bbox_xywh_seq"].float()
    valid_seq = batch["valid_seq"].float()
    paths_blob = batch["search_image_paths_str"]
    return template, init_box_xywh, gt_seq, valid_seq, paths_blob


# =========================================================
# Scheduler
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
            alpha = epoch / float(self.warmup_epochs)
            return self.base_lr * alpha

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


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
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
# Curves / history
# =========================================================
def save_history_json(history: Dict[str, List[float]], save_path: str) -> None:
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def save_training_curves(history: Dict[str, List[float]], save_dir: str) -> None:
    ensure_dir(save_dir)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    def _save_curve(y1, y2, title, ylabel, fname, label1, label2):
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, y1, label=label1)
        plt.plot(epochs, y2, label=label2)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, fname))
        plt.close()

    _save_curve(history["train_loss"], history["val_loss"], "Training / Validation Loss", "Loss", "loss_curve.png", "train_loss", "val_loss")
    _save_curve(history["train_iou"], history["val_iou"], "Training / Validation IoU", "IoU", "iou_curve.png", "train_iou", "val_iou")
    _save_curve(history["train_score"], history["val_score"], "Training / Validation Score", "Score", "score_curve.png", "train_score", "val_score")
    _save_curve(history["train_state_norm"], history["val_state_norm"], "Training / Validation State Norm", "State Norm", "state_norm_curve.png", "train_state_norm", "val_state_norm")

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["lr"], label="lr")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate Schedule")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "lr_curve.png"))
    plt.close()


# =========================================================
# Train / val
# =========================================================
def run_batch_rollout(
    model,
    criterion,
    batch,
    cfg,
    device,
    epoch: int,
    is_train: bool,
):
    template_batch, init_box_batch, gt_seq_batch, valid_seq_batch, paths_blob_batch = parse_temporal_batch(batch, cfg)
    batch_size = template_batch.shape[0]

    loss_list = []
    cls_list = []
    l1_list = []
    giou_list = []
    iou_list = []
    score_list = []
    score_tgt_list = []
    seq_len_list = []
    state_norm_list = []
    temp_loss_list = []
    tf_prob_list = []

    final_outputs_any = None
    final_target_any = None
    final_search_tensor_any = None

    skipped = 0

    for b in range(batch_size):
        template_b = template_batch[b]
        init_box_b = init_box_batch[b]
        gt_seq_b = gt_seq_batch[b]
        valid_seq_b = valid_seq_batch[b]
        paths_b = split_paths(paths_blob_batch[b])

        loss_b, loss_dict_b, final_outputs_b, final_target_b, stats_b = run_one_sequence_rollout(
            model=model,
            criterion=criterion,
            template=template_b,
            init_box_xywh=init_box_b,
            search_image_paths=paths_b,
            gt_box_seq=gt_seq_b,
            valid_seq=valid_seq_b,
            cfg=cfg,
            device=device,
            epoch=epoch,
            is_train=is_train,
        )

        if stats_b is not None and stats_b.get("skip_batch", False):
            skipped += 1
            continue

        loss_list.append(loss_b)
        cls_list.append(loss_dict_b["loss_cls"])
        l1_list.append(loss_dict_b["loss_l1"])
        giou_list.append(loss_dict_b["loss_giou"])
        iou_list.append(torch.tensor(stats_b["iou"], device=device))
        score_list.append(torch.tensor(stats_b["score"], device=device))
        score_tgt_list.append(torch.tensor(stats_b["score_tgt"], device=device))
        seq_len_list.append(torch.tensor(float(stats_b["seq_len"]), device=device))
        state_norm_list.append(torch.tensor(stats_b["state_norm"], device=device))
        temp_loss_list.append(torch.tensor(stats_b["temporal_loss"], device=device))
        tf_prob_list.append(torch.tensor(stats_b["teacher_force_prob"], device=device))

        final_outputs_any = final_outputs_b
        final_target_any = final_target_b
        final_search_tensor_any = stats_b.get("final_search_tensor_for_vis", None)

    if len(loss_list) == 0:
        return None, None, None, None, {
            "skip_batch": True,
            "skip_reason": "all_samples_skipped",
        }, None

    out_loss = torch.stack(loss_list).mean()
    out_dict = {
        "loss_cls": torch.stack(cls_list).mean(),
        "loss_l1": torch.stack(l1_list).mean(),
        "loss_giou": torch.stack(giou_list).mean(),
    }
    stats = {
        "iou": float(torch.stack(iou_list).mean().item()),
        "score": float(torch.stack(score_list).mean().item()),
        "score_tgt": float(torch.stack(score_tgt_list).mean().item()),
        "seq_len": float(torch.stack(seq_len_list).mean().item()),
        "state_norm": float(torch.stack(state_norm_list).mean().item()),
        "teacher_force_prob": float(torch.stack(tf_prob_list).mean().item()),
        "temporal_loss": float(torch.stack(temp_loss_list).mean().item()),
        "skip_batch": False,
        "skipped_samples": skipped,
    }
    return out_loss, out_dict, final_outputs_any, final_target_any, stats, final_search_tensor_any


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
    epoch_start_time: float,
    preview_dir: str,
):
    model.train()

    loss_meter = AverageMeter("loss")
    cls_meter = AverageMeter("cls")
    l1_meter = AverageMeter("l1")
    giou_meter = AverageMeter("giou")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_target_meter = AverageMeter("score_tgt")
    seq_len_meter = AverageMeter("seq_len")
    state_norm_meter = AverageMeter("state_norm")
    temp_loss_meter = AverageMeter("temp_loss")
    tf_prob_meter = AverageMeter("tf_prob")

    num_batches = len(loader)
    skipped_batches = 0

    for batch_idx, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=(cfg.train.amp and device.type == "cuda")):
            loss, loss_dict, final_outputs, final_target_boxes, stats, final_search_tensor = run_batch_rollout(
                model=model,
                criterion=criterion,
                batch=batch,
                cfg=cfg,
                device=device,
                epoch=epoch,
                is_train=True,
            )

        if stats is not None and stats.get("skip_batch", False):
            skipped_batches += 1
            print(f"[Warning] Skip batch epoch={epoch} batch={batch_idx} reason={stats.get('skip_reason', 'unknown')}")
            optimizer.zero_grad(set_to_none=True)
            continue

        if loss is None or (not torch.isfinite(loss)):
            skipped_batches += 1
            print(f"[Warning] Non-finite loss epoch={epoch} batch={batch_idx}. Skipping.")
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

        pred_boxes = final_outputs["pred_boxes"]
        pred_scores = final_outputs["pred_scores"]

        loss_meter.update(loss.item(), 1)
        cls_meter.update(loss_dict["loss_cls"].item(), 1)
        l1_meter.update(loss_dict["loss_l1"].item(), 1)
        giou_meter.update(loss_dict["loss_giou"].item(), 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_target_meter.update(stats["score_tgt"], 1)
        seq_len_meter.update(stats["seq_len"], 1)
        state_norm_meter.update(stats["state_norm"], 1)
        temp_loss_meter.update(stats["temporal_loss"], 1)
        tf_prob_meter.update(stats["teacher_force_prob"], 1)

        epoch_eta = compute_eta(epoch_start_time, batch_idx, num_batches)
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"[Train] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"Cls {cls_meter.avg:.4f} | "
            f"L1 {l1_meter.avg:.4f} | "
            f"GIoU {giou_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"Score {score_meter.avg:.4f} | "
            f"ScoreTgt {score_target_meter.avg:.4f} | "
            f"Temp {temp_loss_meter.avg:.4f} | "
            f"TFProb {tf_prob_meter.avg:.3f} | "
            f"SeqLen {seq_len_meter.avg:.2f} | "
            f"StateNorm {state_norm_meter.avg:.4f} | "
            f"Skipped {skipped_batches} | "
            f"LR {lr_now:.6e} | "
            f"ETA {epoch_eta}"
        )

        if (
            batch_idx == 1
            and final_outputs is not None
            and final_target_boxes is not None
            and final_search_tensor is not None
        ):
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"train_epoch_{epoch:03d}.jpg")
            title = (
                f"Train E{epoch:03d} "
                f"IoU={stats['iou']:.3f} "
                f"PredScore={pred_scores.detach().sigmoid().mean().item():.3f} "
                f"TF={stats['teacher_force_prob']:.2f}"
            )
            draw_boxes_on_search_image(
                search_tensor=final_search_tensor,
                gt_box_norm=final_target_boxes[0].detach().cpu(),
                pred_box_norm=pred_boxes[0].detach().cpu(),
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
            )

    return {
        "loss": loss_meter.avg,
        "cls": cls_meter.avg,
        "l1": l1_meter.avg,
        "giou": giou_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "seq_len": seq_len_meter.avg,
        "state_norm": state_norm_meter.avg,
        "temporal_loss": temp_loss_meter.avg,
        "teacher_force_prob": tf_prob_meter.avg,
        "skipped_batches": skipped_batches,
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

    loss_meter = AverageMeter("loss")
    cls_meter = AverageMeter("cls")
    l1_meter = AverageMeter("l1")
    giou_meter = AverageMeter("giou")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_target_meter = AverageMeter("score_tgt")
    seq_len_meter = AverageMeter("seq_len")
    state_norm_meter = AverageMeter("state_norm")
    temp_loss_meter = AverageMeter("temp_loss")

    num_batches = len(loader)
    start_time = time.time()
    skipped_batches = 0

    for batch_idx, batch in enumerate(loader, start=1):
        loss, loss_dict, final_outputs, final_target_boxes, stats, final_search_tensor = run_batch_rollout(
            model=model,
            criterion=criterion,
            batch=batch,
            cfg=cfg,
            device=device,
            epoch=epoch,
            is_train=False,
        )

        if stats is not None and stats.get("skip_batch", False):
            skipped_batches += 1
            print(f"[Warning] Skip val batch epoch={epoch} batch={batch_idx} reason={stats.get('skip_reason', 'unknown')}")
            continue

        if loss is None or (not torch.isfinite(loss)):
            skipped_batches += 1
            print(f"[Warning] Non-finite val loss epoch={epoch} batch={batch_idx}. Skipping.")
            continue

        pred_boxes = final_outputs["pred_boxes"]
        pred_scores = final_outputs["pred_scores"]

        loss_meter.update(loss.item(), 1)
        cls_meter.update(loss_dict["loss_cls"].item(), 1)
        l1_meter.update(loss_dict["loss_l1"].item(), 1)
        giou_meter.update(loss_dict["loss_giou"].item(), 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_target_meter.update(stats["score_tgt"], 1)
        seq_len_meter.update(stats["seq_len"], 1)
        state_norm_meter.update(stats["state_norm"], 1)
        temp_loss_meter.update(stats["temporal_loss"], 1)

        eta = compute_eta(start_time, batch_idx, num_batches)
        print(
            f"[Valid] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"Cls {cls_meter.avg:.4f} | "
            f"L1 {l1_meter.avg:.4f} | "
            f"GIoU {giou_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"Score {score_meter.avg:.4f} | "
            f"ScoreTgt {score_target_meter.avg:.4f} | "
            f"Temp {temp_loss_meter.avg:.4f} | "
            f"SeqLen {seq_len_meter.avg:.2f} | "
            f"StateNorm {state_norm_meter.avg:.4f} | "
            f"Skipped {skipped_batches} | "
            f"ETA {eta}"
        )

        if (
            batch_idx == 1
            and final_outputs is not None
            and final_target_boxes is not None
            and final_search_tensor is not None
        ):
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"val_epoch_{epoch:03d}.jpg")
            title = (
                f"Val E{epoch:03d} "
                f"IoU={stats['iou']:.3f} "
                f"PredScore={pred_scores.detach().sigmoid().mean().item():.3f}"
            )
            draw_boxes_on_search_image(
                search_tensor=final_search_tensor,
                gt_box_norm=final_target_boxes[0].detach().cpu(),
                pred_box_norm=pred_boxes[0].detach().cpu(),
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
            )

    return {
        "loss": loss_meter.avg,
        "cls": cls_meter.avg,
        "l1": l1_meter.avg,
        "giou": giou_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "seq_len": seq_len_meter.avg,
        "state_norm": state_norm_meter.avg,
        "temporal_loss": temp_loss_meter.avg,
        "skipped_batches": skipped_batches,
    }


@torch.no_grad()
def validate_online_style(
    model,
    loader,
    device,
    cfg,
    epoch: int,
):
    model.eval()

    mean_iou_meter = AverageMeter("online_mean_iou")
    drift_rate_meter = AverageMeter("online_drift_rate")
    success_rate_meter = AverageMeter("online_success_rate")

    drift_iou_thr = get_drift_iou_threshold(cfg)
    drift_patience = get_drift_patience(cfg)
    max_batches = get_online_val_max_sequences(cfg)

    num_done = 0
    criterion = build_tracking_loss_from_config(cfg).to(device)

    for batch_idx, batch in enumerate(loader, start=1):
        if num_done >= max_batches:
            break

        template_batch, init_box_batch, gt_seq_batch, valid_seq_batch, paths_blob_batch = parse_temporal_batch(batch, cfg)
        B = template_batch.shape[0]

        for b in range(B):
            if num_done >= max_batches:
                break

            paths_b = split_paths(paths_blob_batch[b])
            gt_b = gt_seq_batch[b]

            _, _, _, _, stats = run_one_sequence_rollout(
                model=model,
                criterion=criterion,
                template=template_batch[b],
                init_box_xywh=init_box_batch[b],
                search_image_paths=paths_b,
                gt_box_seq=gt_b,
                valid_seq=valid_seq_batch[b],
                cfg=cfg,
                device=device,
                epoch=epoch,
                is_train=False,
            )
            if stats is None or stats.get("skip_batch", False):
                continue

            mean_iou_b = stats["iou"]
            below = 1.0 if mean_iou_b < drift_iou_thr else 0.0
            drift_rate_b = below
            success_rate_b = 0.0 if below > 0.5 and drift_patience <= 1 else 1.0

            mean_iou_meter.update(mean_iou_b, 1)
            drift_rate_meter.update(drift_rate_b, 1)
            success_rate_meter.update(success_rate_b, 1)
            num_done += 1

    return {
        "mean_iou": mean_iou_meter.avg,
        "drift_rate": drift_rate_meter.avg,
        "success_rate": success_rate_meter.avg,
        "num_sequences": num_done,
    }


# =========================================================
# Sanity check
# =========================================================
@torch.no_grad()
def sanity_check_pipeline(cfg):
    device = get_device()
    dataset = GOT10KTrackingDataset(cfg=cfg, split="train", transform=None, normalize=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    model = build_smtrack_sair_from_config(cfg).to(device)
    criterion = build_tracking_loss_from_config(cfg).to(device)

    loss, loss_dict, final_outputs, final_target_boxes, stats, final_search_tensor = run_batch_rollout(
        model=model,
        criterion=criterion,
        batch=batch,
        cfg=cfg,
        device=device,
        epoch=1,
        is_train=False,
    )

    print("\n=== train.py sanity check ===")
    print("loss:", None if loss is None else float(loss.item()))
    print("loss_cls:", None if loss_dict is None else float(loss_dict["loss_cls"].item()))
    print("pred_boxes shape:", None if final_outputs is None else tuple(final_outputs["pred_boxes"].shape))
    print("pred_scores shape:", None if final_outputs is None else tuple(final_outputs["pred_scores"].shape))
    print("target_boxes shape:", None if final_target_boxes is None else tuple(final_target_boxes.shape))
    print("final_search_tensor shape:", None if final_search_tensor is None else tuple(final_search_tensor.shape))
    print("stats:", stats)
    print("PASS: infer-consistent train rollout structure looks correct")


# =========================================================
# Main
# =========================================================
def main():
    cfg = get_config()
    set_seed(cfg.train.seed)

    if bool(getattr(cfg.train, "sanity_check_only", False)):
        sanity_check_pipeline(cfg)
        return

    device = get_device()
    print(f"[Device] {device}")

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    vis_dir = os.path.join(exp_dir, "visualizations")
    curve_dir = os.path.join(exp_dir, "curves")

    ensure_dir(exp_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)
    ensure_dir(curve_dir)

    train_dataset = GOT10KTrackingDataset(cfg=cfg, split="train", transform=None, normalize=True)
    val_dataset = GOT10KTrackingDataset(cfg=cfg, split="val", transform=None, normalize=True)

    num_workers = get_num_workers(cfg)
    pin_memory = bool(getattr(cfg.train, "pin_memory", True))
    persistent_workers = num_workers > 0
    prefetch_factor = int(getattr(cfg.train, "prefetch_factor", 2)) if num_workers > 0 else None

    train_loader_kwargs = dict(
        dataset=train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=persistent_workers,
    )
    if prefetch_factor is not None:
        train_loader_kwargs["prefetch_factor"] = prefetch_factor

    val_loader_kwargs = dict(
        dataset=val_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=persistent_workers,
    )
    if prefetch_factor is not None:
        val_loader_kwargs["prefetch_factor"] = prefetch_factor

    train_loader = DataLoader(**train_loader_kwargs)
    val_loader = DataLoader(**val_loader_kwargs)

    model = build_smtrack_sair_from_config(cfg).to(device)
    criterion = build_tracking_loss_from_config(cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=(0.9, 0.999),
    )

    warmup_epochs = int(getattr(cfg.train, "warmup_epochs", 5))
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        base_lr=cfg.train.lr,
        min_lr=cfg.train.min_lr,
        total_epochs=cfg.train.epochs,
        warmup_epochs=warmup_epochs,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.train.amp and device.type == "cuda"))

    print(f"[Model] parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"[Train Dataset] {len(train_dataset):,}")
    print(f"[Val Dataset] {len(val_dataset):,}")
    print(f"[Batch Size] {cfg.train.batch_size}")
    print(f"[Num Workers] {num_workers}")
    print(f"[Warmup Epochs] {warmup_epochs}")
    print(f"[Final Box Aux Weight] {get_final_box_aux_weight(cfg)}")
    print(f"[Teacher Force Schedule] {get_use_teacher_force_schedule(cfg)}")
    print(
        f"[Teacher Force Prob Start/Mid/End] "
        f"{getattr(cfg.train, 'teacher_force_prob_start', 0.3)} / "
        f"{getattr(cfg.train, 'teacher_force_prob_mid', 0.1)} / "
        f"{getattr(cfg.train, 'teacher_force_prob_end', 0.0)}"
    )

    history = {
        "train_loss": [],
        "train_cls": [],
        "train_l1": [],
        "train_giou": [],
        "train_iou": [],
        "train_score": [],
        "train_seq_len": [],
        "train_state_norm": [],
        "train_temporal_loss": [],
        "train_teacher_force_prob": [],
        "val_loss": [],
        "val_cls": [],
        "val_l1": [],
        "val_giou": [],
        "val_iou": [],
        "val_score": [],
        "val_seq_len": [],
        "val_state_norm": [],
        "val_temporal_loss": [],
        "online_val_mean_iou": [],
        "online_val_drift_rate": [],
        "online_val_success_rate": [],
        "lr": [],
    }

    best_val_iou = -1.0
    best_online_mean_iou = -1.0
    global_start_time = time.time()

    for epoch in range(1, cfg.train.epochs + 1):
        print("\n" + "=" * 120)
        print(f"[Epoch {epoch:03d}/{cfg.train.epochs:03d}] START")
        print("=" * 120)

        epoch_start = time.time()
        teacher_force_prob_epoch = get_teacher_force_prob_for_epoch(cfg, epoch)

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
            epoch_start_time=epoch_start,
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

        online_val_stats = {
            "mean_iou": 0.0,
            "drift_rate": 0.0,
            "success_rate": 0.0,
            "num_sequences": 0,
        }
        if get_use_online_validation(cfg) and (epoch % get_online_val_freq(cfg) == 0):
            online_val_stats = validate_online_style(
                model=model,
                loader=val_loader,
                device=device,
                cfg=cfg,
                epoch=epoch,
            )

        scheduler.step()

        epoch_time = time.time() - epoch_start
        total_elapsed = time.time() - global_start_time
        remaining = (total_elapsed / epoch) * (cfg.train.epochs - epoch)

        history["train_loss"].append(train_stats["loss"])
        history["train_cls"].append(train_stats["cls"])
        history["train_l1"].append(train_stats["l1"])
        history["train_giou"].append(train_stats["giou"])
        history["train_iou"].append(train_stats["iou"])
        history["train_score"].append(train_stats["score"])
        history["train_seq_len"].append(train_stats["seq_len"])
        history["train_state_norm"].append(train_stats["state_norm"])
        history["train_temporal_loss"].append(train_stats["temporal_loss"])
        history["train_teacher_force_prob"].append(train_stats["teacher_force_prob"])

        history["val_loss"].append(val_stats["loss"])
        history["val_cls"].append(val_stats["cls"])
        history["val_l1"].append(val_stats["l1"])
        history["val_giou"].append(val_stats["giou"])
        history["val_iou"].append(val_stats["iou"])
        history["val_score"].append(val_stats["score"])
        history["val_seq_len"].append(val_stats["seq_len"])
        history["val_state_norm"].append(val_stats["state_norm"])
        history["val_temporal_loss"].append(val_stats["temporal_loss"])

        history["online_val_mean_iou"].append(online_val_stats["mean_iou"])
        history["online_val_drift_rate"].append(online_val_stats["drift_rate"])
        history["online_val_success_rate"].append(online_val_stats["success_rate"])
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        save_history_json(history, os.path.join(exp_dir, "history.json"))
        save_training_curves(history, curve_dir)

        print("-" * 120)
        print(
            f"[Epoch {epoch:03d}/{cfg.train.epochs:03d}] "
            f"Time {format_time(epoch_time)} | "
            f"Total Elapsed {format_time(total_elapsed)} | "
            f"Remaining {format_time(remaining)}"
        )
        print(
            f"[Train] Loss {train_stats['loss']:.4f} | "
            f"Cls {train_stats['cls']:.4f} | "
            f"L1 {train_stats['l1']:.4f} | "
            f"GIoU {train_stats['giou']:.4f} | "
            f"IoU {train_stats['iou']:.4f} | "
            f"Score {train_stats['score']:.4f} | "
            f"Temp {train_stats['temporal_loss']:.4f} | "
            f"TFProb {train_stats['teacher_force_prob']:.3f} | "
            f"SeqLen {train_stats['seq_len']:.2f} | "
            f"StateNorm {train_stats['state_norm']:.4f} | "
            f"Skipped {train_stats['skipped_batches']}"
        )
        print(
            f"[Valid] Loss {val_stats['loss']:.4f} | "
            f"Cls {val_stats['cls']:.4f} | "
            f"L1 {val_stats['l1']:.4f} | "
            f"GIoU {val_stats['giou']:.4f} | "
            f"IoU {val_stats['iou']:.4f} | "
            f"Score {val_stats['score']:.4f} | "
            f"Temp {val_stats['temporal_loss']:.4f} | "
            f"SeqLen {val_stats['seq_len']:.2f} | "
            f"StateNorm {val_stats['state_norm']:.4f} | "
            f"Skipped {val_stats['skipped_batches']}"
        )
        if get_use_online_validation(cfg):
            print(
                f"[Online Val] MeanIoU {online_val_stats['mean_iou']:.4f} | "
                f"DriftRate {online_val_stats['drift_rate']:.4f} | "
                f"NoResetSuccess {online_val_stats['success_rate']:.4f} | "
                f"Seqs {online_val_stats['num_sequences']}"
            )
        print(f"[Teacher Force Prob @ Epoch] {teacher_force_prob_epoch:.3f}")
        print(f"[LR] {optimizer.param_groups[0]['lr']:.6e}")
        print("-" * 120)

        latest_path = os.path.join(ckpt_dir, "latest.pth")
        save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, latest_path)

        epoch_path = os.path.join(
            ckpt_dir,
            f"epoch_{epoch:03d}_valIoU_{val_stats['iou']:.4f}_valLoss_{val_stats['loss']:.4f}.pth",
        )
        save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, epoch_path)

        if val_stats["iou"] > best_val_iou:
            best_val_iou = val_stats["iou"]
            best_path = os.path.join(ckpt_dir, "best.pth")
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, best_path)
            print(f"[Best Updated - Batch Val] epoch={epoch:03d} | val_iou={best_val_iou:.4f}")

        if get_use_online_validation(cfg) and online_val_stats["mean_iou"] > best_online_mean_iou:
            best_online_mean_iou = online_val_stats["mean_iou"]
            best_online_path = os.path.join(ckpt_dir, "best_online.pth")
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, best_online_path)
            print(f"[Best Updated - Online Val] epoch={epoch:03d} | online_mean_iou={best_online_mean_iou:.4f}")

    print("\nTraining completed.")
    print(f"Best batch validation IoU: {best_val_iou:.4f}")
    if get_use_online_validation(cfg):
        print(f"Best online validation Mean IoU: {best_online_mean_iou:.4f}")
    print(f"Artifacts saved to: {exp_dir}")


if __name__ == "__main__":
    main()