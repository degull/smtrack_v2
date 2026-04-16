from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from datasets.transforms import build_eval_transforms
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

    x1 = cx - crop_size / 2.0
    y1 = cy - crop_size / 2.0
    x2 = cx + crop_size / 2.0
    y2 = cy + crop_size / 2.0

    left_pad = int(max(0.0, -x1))
    top_pad = int(max(0.0, -y1))
    right_pad = int(max(0.0, x2 - img_w))
    bottom_pad = int(max(0.0, y2 - img_h))

    if left_pad > 0 or top_pad > 0 or right_pad > 0 or bottom_pad > 0:
        img_np = np.asarray(image, dtype=np.uint8)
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
    shift_penalty = 1.0 / (1.0 + max(0.0, shift_ratio - 1.0) * 2.5)

    scale_ratio = scale_change / max(max_scale_change, 1e-6)
    scale_penalty = 1.0 / (1.0 + max(0.0, scale_ratio - 1.0) * 2.5)

    return float(np.clip(shift_penalty * scale_penalty, 0.03, 1.0))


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
    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)
    params = get_tracking_policy_params(cfg)

    prev_box_xywh = sanitize_box_xywh(current_box_xywh.copy(), img_w, img_h)
    if last_good_box_xywh is None:
        last_good_box_xywh = prev_box_xywh.copy()
    else:
        last_good_box_xywh = sanitize_box_xywh(last_good_box_xywh.copy(), img_w, img_h)

    adaptive_search_factor = params.base_search_factor
    if reject_streak > 0:
        adaptive_search_factor = min(
            params.max_search_factor,
            params.base_search_factor * (params.reject_recovery_search_gain ** min(reject_streak, 6)),
        )
    elif accept_streak >= 3:
        adaptive_search_factor = max(params.min_search_factor, params.base_search_factor * 0.95)

    search_crop, crop_info = sample_target(
        image,
        prev_box_xywh,
        search_area_factor=adaptive_search_factor,
        output_size=cfg.model.search_size,
    )
    search_tensor = preprocess_crop_to_model_tensor(search_crop, mean, std, device=device)

    prev_box_crop_norm_np = box_xywh_to_crop_cxcywh_norm(prev_box_xywh, crop_info)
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
    scale_change = motion_scale["scale_change"]

    motion_penalty = soft_motion_penalty(
        center_shift=motion_scale["center_shift"],
        allowed_shift=allowed_shift,
        scale_change=scale_change,
        max_scale_change=params.max_scale_change,
    )
    edge_penalty = 0.5 if edge_name != "" else 1.0
    consistency_penalty = float(np.clip(motion_penalty * edge_penalty, 0.02, 1.0))
    final_confidence = float(pred_score * consistency_penalty)

    hard_reject = False
    suspicious = False
    hard_reason = "accepted"

    # --------------------------------------------------
    # hard reject: score + consistency
    # --------------------------------------------------
    if pred_score < params.emergency_score_threshold:
        hard_reject = True
        hard_reason = "very_low_score"
    elif motion_scale["center_shift"] > allowed_shift * params.hard_reject_motion_ratio:
        hard_reject = True
        hard_reason = "excessive_motion"
    elif scale_change > params.max_scale_change * params.hard_reject_scale_ratio:
        hard_reject = True
        hard_reason = "excessive_scale"
    elif params.reject_edge_sticky and edge_name != "" and pred_score < params.reject_edge_score_threshold:
        hard_reject = True
        hard_reason = f"edge_sticky_{edge_name}"

    candidate_box_xywh = clamp_box_size_relative(
        box_xywh=raw_pred_box_xywh,
        ref_box_xywh=prev_box_xywh,
        min_scale=params.size_clamp_min_scale,
        max_scale=params.size_clamp_max_scale,
        img_w=img_w,
        img_h=img_h,
    )
    candidate_box_xywh = sanitize_box_xywh(candidate_box_xywh, img_w, img_h)

    if hard_reject:
        final_box_xywh = last_good_box_xywh.copy()
        reject_streak_next = reject_streak + 1
        accept_streak_next = 0
        h_prev_list_next = h_prev_list
        update_alpha = 0.0
        reason = hard_reason
        last_good_box_xywh_next = last_good_box_xywh.copy()
    else:
        # suspicious but not hard reject
        if final_confidence < params.score_threshold:
            suspicious = True
        if motion_scale["center_shift"] > allowed_shift * params.suspicious_motion_ratio:
            suspicious = True
        if scale_change > params.max_scale_change * params.suspicious_scale_ratio:
            suspicious = True

        if params.use_confidence_weighted_update:
            base_alpha = confidence_to_alpha(
                score=final_confidence,
                low=params.confidence_low,
                high=params.confidence_high,
                alpha_low=params.alpha_low,
                alpha_high=params.alpha_high,
            )
        else:
            base_alpha = params.smooth_alpha

        # suspicious면 더 느리게 업데이트
        if suspicious:
            base_alpha = min(base_alpha, 0.15)

        update_alpha = float(np.clip(base_alpha * consistency_penalty, 0.03, 0.90))
        final_box_xywh = blend_boxes_xywh(prev_box_xywh, candidate_box_xywh, update_alpha)
        final_box_xywh = sanitize_box_xywh(final_box_xywh, img_w, img_h)

        if suspicious:
            reject_streak_next = reject_streak + 1
            accept_streak_next = 0
            h_prev_list_next = h_prev_list
            reason = "suspicious_soft_update"
            last_good_box_xywh_next = last_good_box_xywh.copy()
        else:
            reject_streak_next = 0
            accept_streak_next = accept_streak + 1
            h_prev_list_next = outputs.get("h_next_list", h_prev_list)
            reason = "accepted"
            if final_confidence >= params.reliable_update_threshold:
                last_good_box_xywh_next = final_box_xywh.copy()
            else:
                last_good_box_xywh_next = last_good_box_xywh.copy()

    return TrackingStepResult(
        outputs=outputs,
        crop_info=crop_info,
        search_tensor=search_tensor.squeeze(0).detach(),

        pred_score=float(pred_score),
        final_confidence=float(final_confidence),
        update_alpha=float(update_alpha),

        raw_pred_box_xywh=raw_pred_box_xywh.copy(),
        candidate_box_xywh=candidate_box_xywh.copy(),
        final_box_xywh=final_box_xywh.copy(),
        last_good_box_xywh_next=last_good_box_xywh_next.copy(),

        reason=reason,
        hard_reject=bool(hard_reject),
        suspicious=bool(suspicious),

        reject_streak_next=int(reject_streak_next),
        accept_streak_next=int(accept_streak_next),
        h_prev_list_next=h_prev_list_next,

        center_shift=float(motion_scale["center_shift"]),
        allowed_shift=float(allowed_shift),
        scale_change=float(scale_change),
        edge_name=edge_name,
        motion_penalty=float(motion_penalty),
        consistency_penalty=float(consistency_penalty),
        max_scale_change_used=float(params.max_scale_change),
        adaptive_search_factor=float(adaptive_search_factor),
    )