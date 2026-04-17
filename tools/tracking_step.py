from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from utils.bbox_ops import box_cxcywh_to_xyxy


# =========================================================
# Basic image / tensor utils
# =========================================================
def ensure_pil_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def preprocess_crop_to_model_tensor(
    crop: Image.Image,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    device: torch.device,
) -> torch.Tensor:
    crop = ensure_pil_rgb(crop)
    x = np.asarray(crop, dtype=np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    x = (x - mean_t) / std_t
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
    box_xyxy = box_cxcywh_to_xyxy(box_cxcywh.unsqueeze(0)).squeeze(0) * size
    return box_xyxy.detach().cpu().numpy().astype(np.float32)


def box_xywh_to_image_cxcywh_norm(box_xywh: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    x, y, w, h = box_xywh.astype(np.float32)
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    return np.array(
        [cx / max(img_w, 1.0), cy / max(img_h, 1.0), w / max(img_w, 1.0), h / max(img_h, 1.0)],
        dtype=np.float32,
    )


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


# =========================================================
# Crop / mapping
# =========================================================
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

    SAFE_MAX_SIDE = 8192.0
    SAFE_MAX_PIXELS = 80_000_000.0
    max_side_by_pixels = float(np.sqrt(SAFE_MAX_PIXELS))
    safe_crop_side = min(SAFE_MAX_SIDE, max_side_by_pixels)
    crop_size = min(crop_size, safe_crop_side)

    x1 = cx - crop_size / 2.0
    y1 = cy - crop_size / 2.0
    x2 = cx + crop_size / 2.0
    y2 = cy + crop_size / 2.0

    x1i = int(math.floor(x1))
    y1i = int(math.floor(y1))
    x2i = int(math.ceil(x2))
    y2i = int(math.ceil(y2))

    crop_w = max(x2i - x1i, 2)
    crop_h = max(y2i - y1i, 2)

    img_np = np.asarray(image, dtype=np.uint8)
    if img_np.ndim == 2:
        img_np = np.stack([img_np, img_np, img_np], axis=-1)
    elif img_np.ndim == 3 and img_np.shape[2] == 4:
        img_np = img_np[:, :, :3]
    elif img_np.ndim == 3 and img_np.shape[2] == 1:
        img_np = np.repeat(img_np, 3, axis=2)

    avg_chans = np.mean(img_np, axis=(0, 1)).astype(np.uint8)

    crop_canvas = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
    crop_canvas[:] = avg_chans

    src_x1 = max(0, x1i)
    src_y1 = max(0, y1i)
    src_x2 = min(img_w, x2i)
    src_y2 = min(img_h, y2i)

    if src_x2 > src_x1 and src_y2 > src_y1:
        dst_x1 = src_x1 - x1i
        dst_y1 = src_y1 - y1i

        patch = img_np[src_y1:src_y2, src_x1:src_x2]
        ph, pw = patch.shape[:2]

        dst_x2 = dst_x1 + pw
        dst_y2 = dst_y1 + ph

        crop_canvas[dst_y1:dst_y2, dst_x1:dst_x2] = patch

    crop = Image.fromarray(crop_canvas, mode="RGB")
    crop = crop.resize((output_size, output_size), Image.BILINEAR)

    left_pad = max(0.0, -x1)
    top_pad = max(0.0, -y1)
    right_pad = max(0.0, x2 - img_w)
    bottom_pad = max(0.0, y2 - img_h)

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

    crop_x1 = crop_info["crop_x1"]
    crop_y1 = crop_info["crop_y1"]
    crop_x2 = crop_info["crop_x2"]
    crop_y2 = crop_info["crop_y2"]
    orig_w = int(crop_info["orig_w"])
    orig_h = int(crop_info["orig_h"])

    crop_w = max(crop_x2 - crop_x1, 1e-6)
    crop_h = max(crop_y2 - crop_y1, 1e-6)

    scale_x = crop_w / crop_size_out
    scale_y = crop_h / crop_size_out

    x1 = crop_x1 + pred_crop_xyxy[0] * scale_x
    y1 = crop_y1 + pred_crop_xyxy[1] * scale_y
    x2 = crop_x1 + pred_crop_xyxy[2] * scale_x
    y2 = crop_y1 + pred_crop_xyxy[3] * scale_y

    box_xyxy = clip_box_xyxy_np(np.array([x1, y1, x2, y2], dtype=np.float32), orig_w, orig_h)
    return xyxy_to_xywh_np(box_xyxy)


# =========================================================
# Policy / motion / score
# =========================================================
@dataclass
class TrackingPolicyParams:
    base_search_factor: float
    min_search_factor: float
    max_search_factor: float

    score_threshold: float
    emergency_score_threshold: float
    template_update_score_threshold: float

    reject_edge_sticky: bool
    reject_edge_score_threshold: float

    max_center_shift_ratio: float
    max_center_shift_pixels: float
    max_scale_change: float

    smooth_alpha: float
    size_clamp_min_scale: float
    size_clamp_max_scale: float

    template_update_interval: int
    reject_recovery_search_gain: float
    max_reject_streak_for_reset: int

    use_confidence_weighted_update: bool
    confidence_low: float
    confidence_high: float
    alpha_low: float
    alpha_high: float

    hard_reject_motion_ratio: float
    hard_reject_scale_ratio: float
    suspicious_motion_ratio: float
    suspicious_scale_ratio: float
    reliable_update_threshold: float

    recovery_trigger_streak: int
    recovery_max_search_factor: float
    recovery_accept_conf: float
    recovery_alpha: float
    recovery_motion_relax: float
    recovery_scale_relax: float
    recovery_soft_reset_streak: int

    recovery_candidate_blend_alpha: float
    recovery_max_center_shift_ratio: float
    recovery_max_size_expand: float

    recovery_force_accept_conf: float
    recovery_force_alpha: float
    recovery_streak_decay: int
    recovery_anchor_mix_alpha: float

    recovery_score_threshold: float
    recovery_use_when_reject_streak: int


@dataclass
class CandidateEval:
    outputs: Dict[str, torch.Tensor]
    crop_info: Dict[str, float]
    search_tensor: torch.Tensor
    anchor_box_xywh: np.ndarray

    raw_pred_box_xywh: np.ndarray
    candidate_box_xywh: np.ndarray
    pred_score: float
    final_confidence: float

    raw_recovery_box_xywh: np.ndarray
    recovery_box_xywh: np.ndarray
    recovery_score: float
    recovery_final_confidence: float

    selected_source: str
    selected_box_xywh: np.ndarray
    selected_score: float
    selected_final_confidence: float

    consistency_penalty: float
    quality_penalty: float
    score_conf_gap: float
    center_shift: float
    allowed_shift: float
    scale_change: float
    edge_name: str
    motion_penalty: float
    max_scale_change_used: float
    adaptive_search_factor: float
    ranking_score: float


@dataclass
class TrackingStepResult:
    outputs: Dict[str, torch.Tensor]
    crop_info: Dict[str, float]
    search_tensor: torch.Tensor

    pred_score: float
    final_confidence: float
    update_alpha: float

    raw_pred_box_xywh: np.ndarray
    candidate_box_xywh: np.ndarray
    final_box_xywh: np.ndarray
    last_good_box_xywh_next: np.ndarray

    reason: str
    hard_reject: bool
    suspicious: bool
    in_recovery: bool

    reject_streak_next: int
    accept_streak_next: int
    h_prev_list_next: Any

    center_shift: float
    allowed_shift: float
    scale_change: float
    edge_name: str
    motion_penalty: float
    consistency_penalty: float
    max_scale_change_used: float
    adaptive_search_factor: float


def get_tracking_policy_params(cfg) -> TrackingPolicyParams:
    test = cfg.test
    return TrackingPolicyParams(
        base_search_factor=float(getattr(test, "search_factor", 4.0)),
        min_search_factor=float(getattr(test, "min_search_factor", 3.6)),
        max_search_factor=float(getattr(test, "max_search_factor", 6.4)),

        score_threshold=float(getattr(test, "accept_score_threshold", 0.40)),
        emergency_score_threshold=float(getattr(test, "emergency_score_threshold", 0.12)),
        template_update_score_threshold=float(getattr(test, "template_update_score_threshold", 0.55)),

        reject_edge_sticky=bool(getattr(test, "reject_edge_sticky", True)),
        reject_edge_score_threshold=float(getattr(test, "reject_edge_score_threshold", 0.30)),

        max_center_shift_ratio=float(getattr(test, "max_center_shift_ratio", 1.6)),
        max_center_shift_pixels=float(getattr(test, "max_center_shift_pixels", 80.0)),
        max_scale_change=float(getattr(test, "max_scale_change", 1.6)),

        smooth_alpha=float(getattr(test, "smooth_alpha", 0.45)),
        size_clamp_min_scale=float(getattr(test, "size_clamp_min_scale", 0.70)),
        size_clamp_max_scale=float(getattr(test, "size_clamp_max_scale", 1.40)),

        template_update_interval=int(getattr(test, "template_update_interval", 8)),
        reject_recovery_search_gain=float(getattr(test, "reject_recovery_search_gain", 1.25)),
        max_reject_streak_for_reset=int(getattr(test, "max_reject_streak_for_reset", 3)),

        use_confidence_weighted_update=bool(getattr(test, "use_confidence_weighted_update", True)),
        confidence_low=float(getattr(test, "confidence_low", 0.30)),
        confidence_high=float(getattr(test, "confidence_high", 0.75)),
        alpha_low=float(getattr(test, "alpha_low", 0.12)),
        alpha_high=float(getattr(test, "alpha_high", 0.60)),

        hard_reject_motion_ratio=float(getattr(test, "hard_reject_motion_ratio", 1.15)),
        hard_reject_scale_ratio=float(getattr(test, "hard_reject_scale_ratio", 1.10)),
        suspicious_motion_ratio=float(getattr(test, "suspicious_motion_ratio", 0.90)),
        suspicious_scale_ratio=float(getattr(test, "suspicious_scale_ratio", 0.95)),
        reliable_update_threshold=float(getattr(test, "reliable_update_threshold", 0.55)),

        recovery_trigger_streak=int(getattr(test, "recovery_trigger_streak", 2)),
        recovery_max_search_factor=float(getattr(test, "recovery_max_search_factor", 10.0)),
        recovery_accept_conf=float(getattr(test, "recovery_accept_conf", 0.15)),
        recovery_alpha=float(getattr(test, "recovery_alpha", 0.28)),
        recovery_motion_relax=float(getattr(test, "recovery_motion_relax", 2.2)),
        recovery_scale_relax=float(getattr(test, "recovery_scale_relax", 1.6)),
        recovery_soft_reset_streak=int(getattr(test, "recovery_soft_reset_streak", 7)),

        recovery_candidate_blend_alpha=float(getattr(test, "recovery_candidate_blend_alpha", 0.45)),
        recovery_max_center_shift_ratio=float(getattr(test, "recovery_max_center_shift_ratio", 1.45)),
        recovery_max_size_expand=float(getattr(test, "recovery_max_size_expand", 1.30)),

        recovery_force_accept_conf=float(getattr(test, "recovery_force_accept_conf", 0.10)),
        recovery_force_alpha=float(getattr(test, "recovery_force_alpha", 0.52)),
        recovery_streak_decay=int(getattr(test, "recovery_streak_decay", 3)),
        recovery_anchor_mix_alpha=float(getattr(test, "recovery_anchor_mix_alpha", 0.55)),

        recovery_score_threshold=float(getattr(test, "recovery_score_threshold", 0.25)),
        recovery_use_when_reject_streak=int(getattr(test, "recovery_use_when_reject_streak", 2)),
    )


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
    shift_penalty = 1.0 / (1.0 + max(0.0, shift_ratio - 1.0) * 1.8)

    scale_ratio = scale_change / max(max_scale_change, 1e-6)
    scale_penalty = 1.0 / (1.0 + max(0.0, scale_ratio - 1.0) * 1.8)

    return float(np.clip(shift_penalty * scale_penalty, 0.08, 1.0))


def edge_sticky(box_xywh: np.ndarray, img_w: int, img_h: int, edge_margin: float = 2.0) -> str:
    x, y, w, h = box_xywh.astype(np.float32)
    if x <= edge_margin:
        return "left"
    if y <= edge_margin:
        return "top"
    if x + w >= img_w - edge_margin:
        return "right"
    if y + h >= img_h - edge_margin:
        return "bottom"
    return ""


def blend_boxes_xywh(prev_box: np.ndarray, new_box: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return (1.0 - alpha) * prev_box.astype(np.float32) + alpha * new_box.astype(np.float32)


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


def stabilize_recovery_candidate(
    anchor_box_xywh: np.ndarray,
    candidate_box_xywh: np.ndarray,
    params: TrackingPolicyParams,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    anchor_cx, anchor_cy = box_center_xywh_np(anchor_box_xywh)
    cand_cx, cand_cy = box_center_xywh_np(candidate_box_xywh)

    anchor_w = max(float(anchor_box_xywh[2]), 1.0)
    anchor_h = max(float(anchor_box_xywh[3]), 1.0)
    cand_w = float(candidate_box_xywh[2])
    cand_h = float(candidate_box_xywh[3])

    max_dx = anchor_w * params.recovery_max_center_shift_ratio
    max_dy = anchor_h * params.recovery_max_center_shift_ratio

    dx = np.clip(cand_cx - anchor_cx, -max_dx, max_dx)
    dy = np.clip(cand_cy - anchor_cy, -max_dy, max_dy)

    cx = anchor_cx + dx
    cy = anchor_cy + dy

    max_w = anchor_w * params.recovery_max_size_expand
    max_h = anchor_h * params.recovery_max_size_expand
    min_w = anchor_w * 0.75
    min_h = anchor_h * 0.75

    w = float(np.clip(cand_w, min_w, max_w))
    h = float(np.clip(cand_h, min_h, max_h))

    x = cx - 0.5 * w
    y = cy - 0.5 * h
    out = np.array([x, y, w, h], dtype=np.float32)
    return sanitize_box_xywh(out, img_w, img_h)


def compute_quality_penalty(
    *,
    pred_score: float,
    motion_penalty: float,
    center_shift: float,
    allowed_shift: float,
    scale_change: float,
    max_scale_change: float,
    edge_name: str,
) -> Tuple[float, float]:
    """
    Stronger penalty for 'high score but low geometric consistency'.
    Returns:
        quality_penalty, score_conf_gap_like
    """
    penalty = 1.0

    shift_ratio = center_shift / max(allowed_shift, 1e-6)
    scale_ratio = scale_change / max(max_scale_change, 1e-6)

    if shift_ratio > 1.00:
        penalty *= 0.10
    elif shift_ratio > 0.85:
        penalty *= 0.35
    elif shift_ratio > 0.70:
        penalty *= 0.60

    if scale_ratio > 1.00:
        penalty *= 0.10
    elif scale_ratio > 0.90:
        penalty *= 0.35
    elif scale_ratio > 0.80:
        penalty *= 0.65

    if edge_name != "":
        penalty *= 0.50

    if motion_penalty < 0.25:
        penalty *= 0.20
    elif motion_penalty < 0.40:
        penalty *= 0.45
    elif motion_penalty < 0.60:
        penalty *= 0.70

    # if score is high but geometry is poor, suppress more
    inconsistency = pred_score * (1.0 - motion_penalty)
    if inconsistency > 0.35:
        penalty *= 0.35
    elif inconsistency > 0.25:
        penalty *= 0.60

    penalty = float(np.clip(penalty, 0.02, 1.0))
    return penalty, float(inconsistency)


def _build_selected_candidate(
    *,
    box_head_box_xywh: np.ndarray,
    box_head_score: float,
    box_head_final_confidence: float,
    recovery_box_xywh: np.ndarray,
    recovery_score: float,
    recovery_final_confidence: float,
    use_recovery: bool,
) -> Tuple[str, np.ndarray, float, float]:
    if use_recovery and recovery_final_confidence >= box_head_final_confidence:
        return (
            "recovery_head",
            recovery_box_xywh.copy(),
            float(recovery_score),
            float(recovery_final_confidence),
        )
    return (
        "box_head",
        box_head_box_xywh.copy(),
        float(box_head_score),
        float(box_head_final_confidence),
    )


def run_single_candidate(
    model,
    template_input_t: torch.Tensor,
    image: Image.Image,
    anchor_box_xywh: np.ndarray,
    search_factor: float,
    h_prev_list,
    cfg,
    device: torch.device,
    params: TrackingPolicyParams,
    in_recovery: bool,
) -> CandidateEval:
    img_w, img_h = image.size
    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)

    search_crop, crop_info = sample_target(
        image,
        anchor_box_xywh,
        search_area_factor=search_factor,
        output_size=cfg.model.search_size,
    )
    search_tensor = preprocess_crop_to_model_tensor(search_crop, mean, std, device=device)

    prev_box_crop_norm_np = box_xywh_to_crop_cxcywh_norm(anchor_box_xywh, crop_info)
    prev_box_crop_norm = torch.from_numpy(prev_box_crop_norm_np).unsqueeze(0).to(
        device=device,
        dtype=torch.float32,
    )

    try:
        outputs = model(
            template=template_input_t,
            search=search_tensor,
            h_prev_list=h_prev_list,
            prev_box=prev_box_crop_norm,
            return_aux=False,
        )
    except TypeError:
        outputs = model(
            template=template_input_t,
            search=search_tensor,
            h_prev_list=h_prev_list,
            return_aux=False,
        )

    pred_box_norm = outputs["pred_boxes"][0]
    pred_score = outputs["pred_scores"][0].sigmoid().item()

    raw_pred_box_xywh = map_pred_box_to_original(
        pred_box_norm_cxcywh=pred_box_norm,
        crop_info=crop_info,
        crop_size_out=cfg.model.search_size,
    )
    raw_pred_box_xywh = sanitize_box_xywh(raw_pred_box_xywh, img_w, img_h)

    motion_scale = compute_motion_and_scale(
        pred_box_xywh=raw_pred_box_xywh,
        prev_box_xywh=anchor_box_xywh,
        crop_info=crop_info,
    )
    allowed_shift = compute_allowed_shift(
        prev_box_xywh=anchor_box_xywh,
        crop_info=crop_info,
        max_center_shift_ratio=params.max_center_shift_ratio,
        max_center_shift_pixels=params.max_center_shift_pixels,
    )

    effective_allowed_shift = allowed_shift * (params.recovery_motion_relax if in_recovery else 1.0)
    effective_max_scale = params.max_scale_change * (params.recovery_scale_relax if in_recovery else 1.0)

    edge_name = edge_sticky(raw_pred_box_xywh, img_w, img_h)
    scale_change = motion_scale["scale_change"]

    motion_penalty = soft_motion_penalty(
        center_shift=motion_scale["center_shift"],
        allowed_shift=effective_allowed_shift,
        scale_change=scale_change,
        max_scale_change=effective_max_scale,
    )
    edge_penalty = 0.80 if edge_name != "" else 1.0
    consistency_penalty = float(np.clip(motion_penalty * edge_penalty, 0.08, 1.0))

    quality_penalty, score_conf_gap_like = compute_quality_penalty(
        pred_score=pred_score,
        motion_penalty=motion_penalty,
        center_shift=motion_scale["center_shift"],
        allowed_shift=effective_allowed_shift,
        scale_change=scale_change,
        max_scale_change=effective_max_scale,
        edge_name=edge_name,
    )

    final_confidence = float(pred_score * consistency_penalty * quality_penalty)
    score_conf_gap = float(max(pred_score - final_confidence, 0.0))

    candidate_box_xywh = clamp_box_size_relative(
        box_xywh=raw_pred_box_xywh,
        ref_box_xywh=anchor_box_xywh,
        min_scale=params.size_clamp_min_scale,
        max_scale=params.size_clamp_max_scale * (1.35 if in_recovery else 1.0),
        img_w=img_w,
        img_h=img_h,
    )
    candidate_box_xywh = sanitize_box_xywh(candidate_box_xywh, img_w, img_h)

    if "recovery_boxes" in outputs and "recovery_scores" in outputs:
        recovery_box_norm = outputs["recovery_boxes"][0]
        recovery_score = outputs["recovery_scores"][0].sigmoid().item()

        raw_recovery_box_xywh = map_pred_box_to_original(
            pred_box_norm_cxcywh=recovery_box_norm,
            crop_info=crop_info,
            crop_size_out=cfg.model.search_size,
        )
        raw_recovery_box_xywh = sanitize_box_xywh(raw_recovery_box_xywh, img_w, img_h)

        recovery_box_xywh = clamp_box_size_relative(
            box_xywh=raw_recovery_box_xywh,
            ref_box_xywh=anchor_box_xywh,
            min_scale=params.size_clamp_min_scale,
            max_scale=params.size_clamp_max_scale * (1.50 if in_recovery else 1.15),
            img_w=img_w,
            img_h=img_h,
        )
        recovery_box_xywh = sanitize_box_xywh(recovery_box_xywh, img_w, img_h)

        recovery_motion_scale = compute_motion_and_scale(
            pred_box_xywh=recovery_box_xywh,
            prev_box_xywh=anchor_box_xywh,
            crop_info=crop_info,
        )
        recovery_motion_penalty = soft_motion_penalty(
            center_shift=recovery_motion_scale["center_shift"],
            allowed_shift=effective_allowed_shift,
            scale_change=recovery_motion_scale["scale_change"],
            max_scale_change=effective_max_scale,
        )
        recovery_edge_name = edge_sticky(recovery_box_xywh, img_w, img_h)
        recovery_edge_penalty = 0.85 if recovery_edge_name != "" else 1.0
        recovery_consistency_penalty = float(
            np.clip(recovery_motion_penalty * recovery_edge_penalty, 0.08, 1.0)
        )

        recovery_quality_penalty, _ = compute_quality_penalty(
            pred_score=recovery_score,
            motion_penalty=recovery_motion_penalty,
            center_shift=recovery_motion_scale["center_shift"],
            allowed_shift=effective_allowed_shift,
            scale_change=recovery_motion_scale["scale_change"],
            max_scale_change=effective_max_scale,
            edge_name=recovery_edge_name,
        )
        recovery_final_confidence = float(recovery_score * recovery_consistency_penalty * recovery_quality_penalty)
    else:
        raw_recovery_box_xywh = raw_pred_box_xywh.copy()
        recovery_box_xywh = candidate_box_xywh.copy()
        recovery_score = pred_score
        recovery_final_confidence = final_confidence

    use_recovery = False
    if in_recovery and recovery_final_confidence >= params.recovery_score_threshold:
        use_recovery = True
    elif (not in_recovery) and recovery_final_confidence >= final_confidence * 1.10:
        use_recovery = True

    selected_source, selected_box_xywh, selected_score, selected_final_confidence = _build_selected_candidate(
        box_head_box_xywh=candidate_box_xywh,
        box_head_score=pred_score,
        box_head_final_confidence=final_confidence,
        recovery_box_xywh=recovery_box_xywh,
        recovery_score=recovery_score,
        recovery_final_confidence=recovery_final_confidence,
        use_recovery=use_recovery,
    )

    if in_recovery:
        selected_box_xywh = stabilize_recovery_candidate(
            anchor_box_xywh=anchor_box_xywh,
            candidate_box_xywh=selected_box_xywh,
            params=params,
            img_w=img_w,
            img_h=img_h,
        )
        selected_box_xywh = blend_boxes_xywh(
            anchor_box_xywh,
            selected_box_xywh,
            params.recovery_candidate_blend_alpha,
        )
        selected_box_xywh = sanitize_box_xywh(selected_box_xywh, img_w, img_h)

    ranking_score = selected_final_confidence
    if motion_scale["center_shift"] > effective_allowed_shift:
        ranking_score *= 0.60
    if scale_change > effective_max_scale:
        ranking_score *= 0.60
    if score_conf_gap > 0.18:
        ranking_score *= 0.50
    elif score_conf_gap > 0.10:
        ranking_score *= 0.75

    return CandidateEval(
        outputs=outputs,
        crop_info=crop_info,
        search_tensor=search_tensor.squeeze(0).detach(),
        anchor_box_xywh=anchor_box_xywh.copy(),

        raw_pred_box_xywh=raw_pred_box_xywh.copy(),
        candidate_box_xywh=candidate_box_xywh.copy(),
        pred_score=float(pred_score),
        final_confidence=float(final_confidence),

        raw_recovery_box_xywh=raw_recovery_box_xywh.copy(),
        recovery_box_xywh=recovery_box_xywh.copy(),
        recovery_score=float(recovery_score),
        recovery_final_confidence=float(recovery_final_confidence),

        selected_source=selected_source,
        selected_box_xywh=selected_box_xywh.copy(),
        selected_score=float(selected_score),
        selected_final_confidence=float(selected_final_confidence),

        consistency_penalty=float(consistency_penalty),
        quality_penalty=float(quality_penalty),
        score_conf_gap=float(score_conf_gap_like if selected_source == "box_head" else max(recovery_score - recovery_final_confidence, 0.0)),
        center_shift=float(motion_scale["center_shift"]),
        allowed_shift=float(effective_allowed_shift),
        scale_change=float(scale_change),
        edge_name=edge_name,
        motion_penalty=float(motion_penalty),
        max_scale_change_used=float(effective_max_scale),
        adaptive_search_factor=float(search_factor),
        ranking_score=float(ranking_score),
    )


def build_recovery_candidates(
    prev_box_xywh: np.ndarray,
    last_good_box_xywh: np.ndarray,
    params: TrackingPolicyParams,
    reject_streak: int,
) -> List[Tuple[np.ndarray, float]]:
    blend_box = blend_boxes_xywh(last_good_box_xywh, prev_box_xywh, 0.5)

    base_gain = params.reject_recovery_search_gain ** min(reject_streak + 1, 10)
    big_factor = min(params.recovery_max_search_factor, params.base_search_factor * base_gain)
    mid_factor = min(params.recovery_max_search_factor, max(params.base_search_factor * 1.6, big_factor * 0.85))
    small_factor = min(params.recovery_max_search_factor, max(params.base_search_factor * 1.2, big_factor * 0.70))

    return [
        (last_good_box_xywh.copy(), big_factor),
        (blend_box.copy(), mid_factor),
        (prev_box_xywh.copy(), small_factor),
    ]


def _is_hard_bad_candidate(
    *,
    selected_score: float,
    selected_final_confidence: float,
    score_conf_gap: float,
    center_shift: float,
    allowed_shift: float,
    scale_change: float,
    max_scale_change: float,
    motion_penalty: float,
    edge_name: str,
    params: TrackingPolicyParams,
) -> Tuple[bool, str]:
    if selected_score < params.emergency_score_threshold:
        return True, "very_low_score"

    # high score but obviously inconsistent
    if selected_score > 0.50 and score_conf_gap > 0.18 and motion_penalty < 0.60:
        return True, "high_score_low_quality"

    if center_shift > allowed_shift * 0.95 and selected_score > 0.45:
        return True, "high_score_excessive_motion"

    if scale_change > max_scale_change * 0.95 and selected_score > 0.45:
        return True, "high_score_excessive_scale"

    if edge_name != "" and selected_score > 0.45 and selected_final_confidence < 0.35:
        return True, f"edge_inconsistent_{edge_name}"

    return False, "ok"


# =========================================================
# Main tracking step
# =========================================================
def tracking_step(
    model,
    template_input_t: torch.Tensor,
    image: Image.Image,
    current_box_xywh: np.ndarray,
    h_prev_list,
    cfg,
    device: torch.device,
    reject_streak: int,
    accept_streak: int,
    last_good_box_xywh: Optional[np.ndarray] = None,
) -> TrackingStepResult:
    image = ensure_pil_rgb(image)
    img_w, img_h = image.size
    params = get_tracking_policy_params(cfg)

    prev_box_xywh = sanitize_box_xywh(current_box_xywh.copy(), img_w, img_h)
    if last_good_box_xywh is None:
        last_good_box_xywh = prev_box_xywh.copy()
    else:
        last_good_box_xywh = sanitize_box_xywh(last_good_box_xywh.copy(), img_w, img_h)

    # recovery 더 빨리 켬
    in_recovery = reject_streak >= max(1, params.recovery_use_when_reject_streak)

    if in_recovery:
        candidate_specs = build_recovery_candidates(
            prev_box_xywh=prev_box_xywh,
            last_good_box_xywh=last_good_box_xywh,
            params=params,
            reject_streak=reject_streak,
        )
        candidate_evals: List[CandidateEval] = []
        for anchor_box_xywh, factor in candidate_specs:
            ev = run_single_candidate(
                model=model,
                template_input_t=template_input_t,
                image=image,
                anchor_box_xywh=anchor_box_xywh,
                search_factor=factor,
                h_prev_list=h_prev_list,
                cfg=cfg,
                device=device,
                params=params,
                in_recovery=True,
            )
            candidate_evals.append(ev)

        best = max(candidate_evals, key=lambda x: x.ranking_score)

        if reject_streak >= 4:
            mix_alpha = min(
                params.recovery_anchor_mix_alpha + 0.05 * min(reject_streak - 4, 4),
                0.80,
            )
            best_candidate_box = blend_boxes_xywh(best.anchor_box_xywh, best.selected_box_xywh, mix_alpha)
            best_candidate_box = sanitize_box_xywh(best_candidate_box, img_w, img_h)
        else:
            best_candidate_box = best.selected_box_xywh.copy()

        hard_reject, hard_reason = _is_hard_bad_candidate(
            selected_score=best.selected_score,
            selected_final_confidence=best.selected_final_confidence,
            score_conf_gap=best.score_conf_gap,
            center_shift=best.center_shift,
            allowed_shift=best.allowed_shift,
            scale_change=best.scale_change,
            max_scale_change=best.max_scale_change_used,
            motion_penalty=best.motion_penalty,
            edge_name=best.edge_name,
            params=params,
        )
        suspicious = False
        reason = f"recovery_multi_candidate:{best.selected_source}"

        if not hard_reject and best.selected_final_confidence >= params.recovery_force_accept_conf:
            update_alpha = params.recovery_force_alpha if reject_streak >= 4 else params.recovery_alpha
            final_box_xywh = blend_boxes_xywh(best.anchor_box_xywh, best_candidate_box, update_alpha)
            final_box_xywh = sanitize_box_xywh(final_box_xywh, img_w, img_h)

            reject_streak_next = max(reject_streak - params.recovery_streak_decay, 0)
            accept_streak_next = 0
            h_prev_list_next = h_prev_list
            suspicious = best.selected_final_confidence < params.score_threshold
            reason = (
                f"recovery_force_accept:{best.selected_source}"
                if reject_streak >= 4
                else f"recovery_reacquire:{best.selected_source}"
            )

            last_good_box_xywh_next = (
                final_box_xywh.copy()
                if best.selected_final_confidence >= params.reliable_update_threshold
                else last_good_box_xywh.copy()
            )
            return TrackingStepResult(
                outputs=best.outputs,
                crop_info=best.crop_info,
                search_tensor=best.search_tensor,

                pred_score=best.selected_score,
                final_confidence=best.selected_final_confidence,
                update_alpha=float(update_alpha),

                raw_pred_box_xywh=best.raw_pred_box_xywh.copy(),
                candidate_box_xywh=best_candidate_box.copy(),
                final_box_xywh=final_box_xywh.copy(),
                last_good_box_xywh_next=last_good_box_xywh_next.copy(),

                reason=reason,
                hard_reject=False,
                suspicious=bool(suspicious),
                in_recovery=True,

                reject_streak_next=int(reject_streak_next),
                accept_streak_next=int(accept_streak_next),
                h_prev_list_next=h_prev_list_next,

                center_shift=best.center_shift,
                allowed_shift=best.allowed_shift,
                scale_change=best.scale_change,
                edge_name=best.edge_name,
                motion_penalty=best.motion_penalty,
                consistency_penalty=best.consistency_penalty,
                max_scale_change_used=best.max_scale_change_used,
                adaptive_search_factor=best.adaptive_search_factor,
            )

        if (not hard_reject) and best.selected_final_confidence >= params.recovery_accept_conf * 0.70:
            update_alpha = min(params.recovery_alpha, 0.28)
            final_box_xywh = blend_boxes_xywh(best.anchor_box_xywh, best_candidate_box, update_alpha)
            final_box_xywh = sanitize_box_xywh(final_box_xywh, img_w, img_h)
            reject_streak_next = max(reject_streak - 1, 0)
            accept_streak_next = 0
            h_prev_list_next = h_prev_list
            suspicious = True
            reason = f"recovery_soft_shift:{best.selected_source}"
        else:
            final_box_xywh = last_good_box_xywh.copy()
            reject_streak_next = reject_streak + 1
            accept_streak_next = 0
            h_prev_list_next = h_prev_list
            update_alpha = 0.0
            reason = f"recovery_reject:{hard_reason}:{best.selected_source}"

        if reject_streak_next >= params.recovery_soft_reset_streak:
            final_box_xywh = blend_boxes_xywh(last_good_box_xywh, best_candidate_box, 0.45)
            final_box_xywh = sanitize_box_xywh(final_box_xywh, img_w, img_h)
            reject_streak_next = max(reject_streak_next - params.recovery_streak_decay, 0)
            reason = f"recovery_soft_reset:{best.selected_source}"

        return TrackingStepResult(
            outputs=best.outputs,
            crop_info=best.crop_info,
            search_tensor=best.search_tensor,

            pred_score=best.selected_score,
            final_confidence=best.selected_final_confidence,
            update_alpha=float(update_alpha),

            raw_pred_box_xywh=best.raw_pred_box_xywh.copy(),
            candidate_box_xywh=best_candidate_box.copy(),
            final_box_xywh=final_box_xywh.copy(),
            last_good_box_xywh_next=last_good_box_xywh.copy(),

            reason=reason,
            hard_reject=bool(hard_reject),
            suspicious=bool(suspicious),
            in_recovery=True,

            reject_streak_next=int(reject_streak_next),
            accept_streak_next=int(accept_streak_next),
            h_prev_list_next=h_prev_list_next,

            center_shift=best.center_shift,
            allowed_shift=best.allowed_shift,
            scale_change=best.scale_change,
            edge_name=best.edge_name,
            motion_penalty=best.motion_penalty,
            consistency_penalty=best.consistency_penalty,
            max_scale_change_used=best.max_scale_change_used,
            adaptive_search_factor=best.adaptive_search_factor,
        )

    normal = run_single_candidate(
        model=model,
        template_input_t=template_input_t,
        image=image,
        anchor_box_xywh=prev_box_xywh,
        search_factor=params.base_search_factor,
        h_prev_list=h_prev_list,
        cfg=cfg,
        device=device,
        params=params,
        in_recovery=False,
    )

    hard_reject, hard_reason = _is_hard_bad_candidate(
        selected_score=normal.selected_score,
        selected_final_confidence=normal.selected_final_confidence,
        score_conf_gap=normal.score_conf_gap,
        center_shift=normal.center_shift,
        allowed_shift=normal.allowed_shift,
        scale_change=normal.scale_change,
        max_scale_change=normal.max_scale_change_used,
        motion_penalty=normal.motion_penalty,
        edge_name=normal.edge_name,
        params=params,
    )

    suspicious = False
    reason = f"accepted:{normal.selected_source}"

    if not hard_reject and normal.selected_final_confidence < params.score_threshold:
        suspicious = True
        reason = f"low_final_conf:{normal.selected_source}"

    if not hard_reject and normal.center_shift > normal.allowed_shift * 0.80:
        suspicious = True
        reason = f"suspicious_motion:{normal.selected_source}"

    if not hard_reject and normal.scale_change > normal.max_scale_change_used * 0.85:
        suspicious = True
        reason = f"suspicious_scale:{normal.selected_source}"

    if not hard_reject and normal.score_conf_gap > 0.12:
        suspicious = True
        reason = f"score_quality_gap:{normal.selected_source}"

    if hard_reject:
        final_box_xywh = last_good_box_xywh.copy()
        update_alpha = 0.0
        reject_streak_next = reject_streak + 1
        accept_streak_next = 0
        h_prev_list_next = h_prev_list
        last_good_box_xywh_next = last_good_box_xywh.copy()
        reason = f"hard_reject:{hard_reason}:{normal.selected_source}"
    else:
        if params.use_confidence_weighted_update:
            base_alpha = confidence_to_alpha(
                score=normal.selected_final_confidence,
                low=params.confidence_low,
                high=params.confidence_high,
                alpha_low=params.alpha_low,
                alpha_high=params.alpha_high,
            )
        else:
            base_alpha = params.smooth_alpha

        if suspicious:
            base_alpha = min(base_alpha, 0.18)

        update_alpha = float(np.clip(base_alpha * normal.consistency_penalty * normal.quality_penalty, 0.03, 0.70))
        final_box_xywh = blend_boxes_xywh(prev_box_xywh, normal.selected_box_xywh, update_alpha)
        final_box_xywh = sanitize_box_xywh(final_box_xywh, img_w, img_h)

        if suspicious:
            reject_streak_next = reject_streak + 1
            accept_streak_next = 0
            h_prev_list_next = h_prev_list
            last_good_box_xywh_next = last_good_box_xywh.copy()
            reason = f"suspicious_soft_update:{reason}"
        else:
            reject_streak_next = 0
            accept_streak_next = accept_streak + 1
            h_prev_list_next = normal.outputs.get("h_next_list", h_prev_list)
            last_good_box_xywh_next = (
                final_box_xywh.copy()
                if normal.selected_final_confidence >= params.reliable_update_threshold
                else last_good_box_xywh.copy()
            )

    return TrackingStepResult(
        outputs=normal.outputs,
        crop_info=normal.crop_info,
        search_tensor=normal.search_tensor,

        pred_score=normal.selected_score,
        final_confidence=normal.selected_final_confidence,
        update_alpha=float(update_alpha),

        raw_pred_box_xywh=normal.raw_pred_box_xywh.copy(),
        candidate_box_xywh=normal.selected_box_xywh.copy(),
        final_box_xywh=final_box_xywh.copy(),
        last_good_box_xywh_next=last_good_box_xywh_next.copy(),

        reason=reason,
        hard_reject=bool(hard_reject),
        suspicious=bool(suspicious),
        in_recovery=False,

        reject_streak_next=int(reject_streak_next),
        accept_streak_next=int(accept_streak_next),
        h_prev_list_next=h_prev_list_next,

        center_shift=normal.center_shift,
        allowed_shift=normal.allowed_shift,
        scale_change=normal.scale_change,
        edge_name=normal.edge_name,
        motion_penalty=normal.motion_penalty,
        consistency_penalty=normal.consistency_penalty,
        max_scale_change_used=normal.max_scale_change_used,
        adaptive_search_factor=normal.adaptive_search_factor,
    )