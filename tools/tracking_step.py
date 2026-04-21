# tools/tracking_step.py

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from datasets.tracking_dataset import ensure_pil_rgb, sample_target, clip_box_xywh, xywh_to_xyxy
from utils.misc import ensure_dir


# =========================================================
# Basic box helpers
# =========================================================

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
    return clip_box_xywh(box_xywh.astype(np.float32), img_w, img_h, min_size=min_size)


def box_center_xywh_np(box: np.ndarray) -> Tuple[float, float]:
    x, y, w, h = box.astype(np.float32)
    return float(x + 0.5 * w), float(y + 0.5 * h)


def box_xywh_to_image_cxcywh_norm(box_xywh: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    x, y, w, h = box_xywh.astype(np.float32)
    cx = (x + 0.5 * w) / max(float(img_w), 1.0)
    cy = (y + 0.5 * h) / max(float(img_h), 1.0)
    wn = w / max(float(img_w), 1.0)
    hn = h / max(float(img_h), 1.0)
    return np.clip(np.array([cx, cy, wn, hn], dtype=np.float32), 0.0, 1.0)


def box_xywh_to_crop_cxcywh_norm(
    box_xywh: np.ndarray,
    crop_info: Dict[str, float],
) -> np.ndarray:
    crop_x1 = float(crop_info["crop_x1"])
    crop_y1 = float(crop_info["crop_y1"])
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


def crop_norm_box_to_xywh_in_image(
    box_cxcywh_norm: np.ndarray,
    crop_info: Dict[str, float],
    crop_size_out: int,
) -> np.ndarray:
    cx_n, cy_n, w_n, h_n = box_cxcywh_norm.astype(np.float32)

    crop_x1 = float(crop_info["crop_x1"])
    crop_y1 = float(crop_info["crop_y1"])
    crop_x2 = float(crop_info["crop_x2"])
    crop_y2 = float(crop_info["crop_y2"])
    orig_w = int(crop_info["orig_w"])
    orig_h = int(crop_info["orig_h"])

    crop_w = max(crop_x2 - crop_x1, 1e-6)
    crop_h = max(crop_y2 - crop_y1, 1e-6)

    cx_crop = cx_n * crop_size_out
    cy_crop = cy_n * crop_size_out
    w_crop = w_n * crop_size_out
    h_crop = h_n * crop_size_out

    scale_x = crop_w / float(crop_size_out)
    scale_y = crop_h / float(crop_size_out)

    cx = crop_x1 + cx_crop * scale_x
    cy = crop_y1 + cy_crop * scale_y
    w = w_crop * scale_x
    h = h_crop * scale_y

    x = cx - 0.5 * w
    y = cy - 0.5 * h

    return sanitize_box_xywh(np.array([x, y, w, h], dtype=np.float32), orig_w, orig_h)


def compute_iou_xywh(box1: np.ndarray, box2: np.ndarray) -> float:
    a = xywh_to_xyxy_np(box1)
    b = xywh_to_xyxy_np(box2)

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area2 = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


# =========================================================
# Image preprocessing
# =========================================================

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


def preprocess_crop_to_model_tensor(
    crop: Image.Image,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    device: torch.device,
) -> torch.Tensor:
    x = pil_to_tensor(crop)
    mean_t = torch.tensor(mean, dtype=x.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(3, 1, 1)
    x = (x - mean_t) / std_t
    return x.unsqueeze(0).to(device)


# =========================================================
# Tracking policy
# =========================================================

@dataclass
class TrackingPolicyParams:
    search_factor: float
    min_search_factor: float
    max_search_factor: float
    accept_score_threshold: float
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


def get_tracking_policy_params(cfg) -> TrackingPolicyParams:
    return TrackingPolicyParams(
        search_factor=float(cfg.test.search_factor),
        min_search_factor=float(cfg.test.min_search_factor),
        max_search_factor=float(cfg.test.max_search_factor),
        accept_score_threshold=float(cfg.test.accept_score_threshold),
        emergency_score_threshold=float(cfg.test.emergency_score_threshold),
        template_update_score_threshold=float(cfg.test.template_update_score_threshold),
        reject_edge_sticky=bool(cfg.test.reject_edge_sticky),
        reject_edge_score_threshold=float(cfg.test.reject_edge_score_threshold),
        max_center_shift_ratio=float(cfg.test.max_center_shift_ratio),
        max_center_shift_pixels=float(cfg.test.max_center_shift_pixels),
        max_scale_change=float(cfg.test.max_scale_change),
        smooth_alpha=float(cfg.test.smooth_alpha),
        size_clamp_min_scale=float(cfg.test.size_clamp_min_scale),
        size_clamp_max_scale=float(cfg.test.size_clamp_max_scale),
        template_update_interval=int(cfg.test.template_update_interval),
        reject_recovery_search_gain=float(cfg.test.reject_recovery_search_gain),
        max_reject_streak_for_reset=int(cfg.test.max_reject_streak_for_reset),
        use_confidence_weighted_update=bool(cfg.test.use_confidence_weighted_update),
        confidence_low=float(cfg.test.confidence_low),
        confidence_high=float(cfg.test.confidence_high),
        alpha_low=float(cfg.test.alpha_low),
        alpha_high=float(cfg.test.alpha_high),
    )


def confidence_to_alpha(score: float, low: float, high: float, alpha_low: float, alpha_high: float) -> float:
    score = float(score)
    if score <= low:
        return float(alpha_low)
    if score >= high:
        return float(alpha_high)
    t = (score - low) / max(high - low, 1e-6)
    return float(alpha_low + t * (alpha_high - alpha_low))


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
    _, _, prev_w, prev_h = prev_box_xywh.astype(np.float32)
    size_ref = max(math.sqrt(max(prev_w * prev_h, 1.0)), 1.0)
    allowed_by_ratio = size_ref * float(max_center_shift_ratio)
    allowed = min(float(max_center_shift_pixels), allowed_by_ratio)
    return float(max(allowed, 4.0))


def edge_sticky(box_xywh: np.ndarray, img_w: int, img_h: int, margin: float = 3.0) -> str:
    x, y, w, h = box_xywh.astype(np.float32)
    x2 = x + w
    y2 = y + h
    flags = []
    if x <= margin:
        flags.append("left")
    if y <= margin:
        flags.append("top")
    if x2 >= img_w - margin:
        flags.append("right")
    if y2 >= img_h - margin:
        flags.append("bottom")
    return "_".join(flags)


def soft_motion_penalty(
    center_shift: float,
    allowed_shift: float,
    scale_change: float,
    max_scale_change: float,
) -> float:
    shift_ratio = float(center_shift) / max(float(allowed_shift), 1e-6)
    scale_ratio = float(scale_change) / max(float(max_scale_change), 1e-6)

    shift_penalty = math.exp(-max(0.0, shift_ratio - 0.5))
    scale_penalty = math.exp(-max(0.0, scale_ratio - 0.8))
    return float(np.clip(shift_penalty * scale_penalty, 0.05, 1.0))


def blend_boxes_xywh(prev_box: np.ndarray, new_box: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return ((1.0 - alpha) * prev_box.astype(np.float32) + alpha * new_box.astype(np.float32)).astype(np.float32)


def clamp_box_size_relative(
    box_xywh: np.ndarray,
    ref_box_xywh: np.ndarray,
    min_scale: float,
    max_scale: float,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    _, _, ref_w, ref_h = ref_box_xywh.astype(np.float32)
    ref_w = max(ref_w, 1.0)
    ref_h = max(ref_h, 1.0)

    cx, cy = box_center_xywh_np(box_xywh)

    min_w = ref_w * min_scale
    max_w = ref_w * max_scale
    min_h = ref_h * min_scale
    max_h = ref_h * max_scale

    w = float(np.clip(box_xywh[2], min_w, max_w))
    h = float(np.clip(box_xywh[3], min_h, max_h))

    x = cx - 0.5 * w
    y = cy - 0.5 * h
    out = np.array([x, y, w, h], dtype=np.float32)
    return sanitize_box_xywh(out, img_w, img_h)


# =========================================================
# Step result
# =========================================================

@dataclass
class TrackingStepResult:
    outputs: Dict[str, Any]
    search_tensor: torch.Tensor
    crop_info: Dict[str, float]
    raw_pred_box_xywh: np.ndarray
    final_box_xywh: np.ndarray
    pred_score: float
    final_confidence: float
    update_alpha: float
    hard_reject: bool
    suspicious: bool
    reason: str
    reject_streak_next: int
    accept_streak_next: int
    h_prev_list_next: Any
    center_shift: float
    allowed_shift: float
    scale_change: float
    max_scale_change_used: float
    edge_name: str
    debug: Dict[str, Any]


# =========================================================
# Main tracking step
# =========================================================

@torch.no_grad()
def tracking_step(
    model,
    template_input_t: torch.Tensor,
    image: Image.Image,
    current_box_xywh: np.ndarray,
    h_prev_list,
    cfg,
    device: torch.device,
    reject_streak: int = 0,
    accept_streak: int = 0,
    last_good_box_xywh: Optional[np.ndarray] = None,
) -> TrackingStepResult:
    image = ensure_pil_rgb(image)
    img_w, img_h = image.size
    prev_box_xywh = sanitize_box_xywh(current_box_xywh.copy(), img_w, img_h)
    if last_good_box_xywh is None:
        last_good_box_xywh = prev_box_xywh.copy()

    params = get_tracking_policy_params(cfg)
    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)

    search_factor = float(params.search_factor)
    if reject_streak > 0:
        search_factor = min(
            params.max_search_factor,
            params.search_factor * (params.reject_recovery_search_gain ** reject_streak),
        )
    search_factor = float(np.clip(search_factor, params.min_search_factor, params.max_search_factor))

    search_crop, _, crop_info = sample_target(
        image,
        prev_box_xywh,
        search_area_factor=search_factor,
        output_size=cfg.model.search_size,
    )
    search_tensor = preprocess_crop_to_model_tensor(search_crop, mean, std, device=device)

    try:
        outputs = model(
            template=template_input_t.to(device),
            search=search_tensor,
            h_prev_list=h_prev_list,
            return_aux=False,
        )
    except TypeError:
        outputs = model(
            template=template_input_t.to(device),
            search=search_tensor,
            h_prev_list=h_prev_list,
        )

    pred_box_norm = outputs["pred_boxes"][0].detach().cpu().numpy().astype(np.float32)
    pred_score = float(outputs["pred_scores"][0].detach().sigmoid().item())

    raw_pred_box_xywh = crop_norm_box_to_xywh_in_image(
        box_cxcywh_norm=pred_box_norm,
        crop_info=crop_info,
        crop_size_out=cfg.model.search_size,
    )
    raw_pred_box_xywh = sanitize_box_xywh(raw_pred_box_xywh, img_w, img_h)

    motion_scale = compute_motion_and_scale(
        pred_box_xywh=raw_pred_box_xywh,
        prev_box_xywh=prev_box_xywh,
        crop_info=crop_info,
    )
    allowed_shift = compute_allowed_shift(
        prev_box_xywh=prev_box_xywh,
        crop_info=crop_info,
        max_center_shift_ratio=params.max_center_shift_ratio,
        max_center_shift_pixels=params.max_center_shift_pixels,
    )
    edge_name = edge_sticky(raw_pred_box_xywh, img_w, img_h)
    scale_change = float(motion_scale["scale_change"])

    hard_reject = False
    suspicious = False
    reason = "accept"

    if pred_score < params.emergency_score_threshold:
        hard_reject = True
        reason = "very_low_score"
    elif params.reject_edge_sticky and edge_name != "" and pred_score < params.reject_edge_score_threshold:
        hard_reject = True
        reason = f"edge_sticky_{edge_name}"
    elif reject_streak >= params.max_reject_streak_for_reset and pred_score < params.accept_score_threshold:
        hard_reject = True
        reason = "long_reject_streak"

    if not hard_reject:
        base_alpha = params.smooth_alpha
        if params.use_confidence_weighted_update:
            base_alpha = confidence_to_alpha(
                score=pred_score,
                low=params.confidence_low,
                high=params.confidence_high,
                alpha_low=params.alpha_low,
                alpha_high=params.alpha_high,
            )

        motion_penalty = soft_motion_penalty(
            center_shift=motion_scale["center_shift"],
            allowed_shift=allowed_shift,
            scale_change=scale_change,
            max_scale_change=params.max_scale_change,
        )

        update_alpha = float(np.clip(base_alpha * motion_penalty, 0.05, 0.95))
        candidate_box_xywh = clamp_box_size_relative(
            box_xywh=raw_pred_box_xywh,
            ref_box_xywh=prev_box_xywh,
            min_scale=params.size_clamp_min_scale,
            max_scale=params.size_clamp_max_scale,
            img_w=img_w,
            img_h=img_h,
        )

        if motion_scale["center_shift"] > allowed_shift:
            suspicious = True
            reason = "large_shift"
        elif scale_change > params.max_scale_change:
            suspicious = True
            reason = "large_scale_change"
        else:
            reason = "accept"

        final_box_xywh = blend_boxes_xywh(prev_box_xywh, candidate_box_xywh, update_alpha)

        if suspicious:
            # do not fully reject; just weaken the update
            final_box_xywh = blend_boxes_xywh(prev_box_xywh, final_box_xywh, 0.35)
            reject_streak_next = reject_streak + 1
            accept_streak_next = 0
            final_confidence = float(pred_score * 0.6)
        else:
            reject_streak_next = 0
            accept_streak_next = accept_streak + 1
            final_confidence = float(pred_score * motion_penalty)
    else:
        update_alpha = 0.0
        final_box_xywh = prev_box_xywh.copy()
        reject_streak_next = reject_streak + 1
        accept_streak_next = 0
        final_confidence = 0.0

    debug = {
        "search_factor_used": search_factor,
        "crop_info": crop_info,
        "pred_box_norm": pred_box_norm.tolist(),
        "raw_pred_box_xywh": raw_pred_box_xywh.tolist(),
        "prev_box_xywh": prev_box_xywh.tolist(),
        "final_box_xywh": final_box_xywh.tolist(),
        "pred_score": float(pred_score),
        "final_confidence": float(final_confidence),
        "update_alpha": float(update_alpha),
        "hard_reject": bool(hard_reject),
        "suspicious": bool(suspicious),
        "reason": str(reason),
        "center_shift": float(motion_scale["center_shift"]),
        "allowed_shift": float(allowed_shift),
        "scale_change": float(scale_change),
        "max_scale_change_used": float(params.max_scale_change),
        "edge_name": str(edge_name),
        "template_shape": list(template_input_t.shape),
        "search_tensor_shape": list(search_tensor.shape),
    }

    return TrackingStepResult(
        outputs=outputs,
        search_tensor=search_tensor[0].detach().cpu(),
        crop_info=crop_info,
        raw_pred_box_xywh=raw_pred_box_xywh,
        final_box_xywh=final_box_xywh,
        pred_score=float(pred_score),
        final_confidence=float(final_confidence),
        update_alpha=float(update_alpha),
        hard_reject=bool(hard_reject),
        suspicious=bool(suspicious),
        reason=str(reason),
        reject_streak_next=int(reject_streak_next),
        accept_streak_next=int(accept_streak_next),
        h_prev_list_next=outputs.get("h_next_list", h_prev_list),
        center_shift=float(motion_scale["center_shift"]),
        allowed_shift=float(allowed_shift),
        scale_change=float(scale_change),
        max_scale_change_used=float(params.max_scale_change),
        edge_name=str(edge_name),
        debug=debug,
    )


# =========================================================
# Debug save helper
# =========================================================

def save_step_debug_json(step_result: TrackingStepResult, save_path: str) -> None:
    ensure_dir(os.path.dirname(save_path))
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(step_result.debug, f, indent=2)


if __name__ == "__main__":
    print("tracking_step.py loaded successfully")