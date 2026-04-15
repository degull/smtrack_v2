from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import torch
from PIL import Image

from utils.bbox_ops import box_cxcywh_to_xyxy


@dataclass
class TrackingPolicyParams:
    base_search_factor: float
    min_search_factor: float
    max_search_factor: float

    score_threshold: float
    emergency_score_threshold: float
    template_update_score_threshold: float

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


@dataclass
class TrackingStepResult:
    outputs: Dict[str, Any]
    search_tensor: torch.Tensor
    search_crop_pil: Image.Image
    crop_info: Dict[str, float]

    prev_box_crop_norm: np.ndarray
    raw_pred_box_xywh: np.ndarray
    candidate_box_xywh: np.ndarray
    final_box_xywh: np.ndarray

    pred_score: float
    update_alpha: float
    final_confidence: float
    hard_reject: bool
    accept_update: bool

    reject_streak_next: int
    accept_streak_next: int
    h_prev_list_next: Any
    reason: str


def get_tracking_policy_params(cfg) -> TrackingPolicyParams:
    return TrackingPolicyParams(
        base_search_factor=float(getattr(cfg.test, "search_factor", cfg.data.search_factor)),
        min_search_factor=float(getattr(cfg.test, "min_search_factor", cfg.data.search_factor)),
        max_search_factor=float(getattr(cfg.test, "max_search_factor", cfg.data.search_factor * 1.6)),
        score_threshold=float(getattr(cfg.test, "accept_score_threshold", 0.40)),
        emergency_score_threshold=float(getattr(cfg.test, "emergency_score_threshold", 0.12)),
        template_update_score_threshold=float(getattr(cfg.test, "template_update_score_threshold", 0.55)),
        max_center_shift_ratio=float(getattr(cfg.test, "max_center_shift_ratio", 1.6)),
        max_center_shift_pixels=float(getattr(cfg.test, "max_center_shift_pixels", 80.0)),
        max_scale_change=float(getattr(cfg.test, "max_scale_change", 1.6)),
        smooth_alpha=float(getattr(cfg.test, "smooth_alpha", 0.45)),
        size_clamp_min_scale=float(getattr(cfg.test, "size_clamp_min_scale", 0.70)),
        size_clamp_max_scale=float(getattr(cfg.test, "size_clamp_max_scale", 1.40)),
        template_update_interval=int(getattr(cfg.test, "template_update_interval", 8)),
        reject_recovery_search_gain=float(getattr(cfg.test, "reject_recovery_search_gain", 1.25)),
        max_reject_streak_for_reset=int(getattr(cfg.test, "max_reject_streak_for_reset", 3)),
        use_confidence_weighted_update=bool(getattr(cfg.test, "use_confidence_weighted_update", True)),
        confidence_low=float(getattr(cfg.test, "confidence_low", 0.30)),
        confidence_high=float(getattr(cfg.test, "confidence_high", 0.75)),
        alpha_low=float(getattr(cfg.test, "alpha_low", 0.12)),
        alpha_high=float(getattr(cfg.test, "alpha_high", 0.55)),
    )


def ensure_pil_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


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
        elif img_np.ndim == 3 and img_np.shape[2] >= 4:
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


def _score_gate(score: float, emergency_thr: float, accept_thr: float) -> float:
    gate = (score - emergency_thr) / max(accept_thr - emergency_thr, 1e-6)
    return float(np.clip(gate, 0.0, 1.0))


def _is_box_near_border(box_xywh: np.ndarray, img_w: int, img_h: int, margin_ratio: float = 0.02) -> bool:
    x, y, w, h = box_xywh.astype(np.float32)
    x2 = x + w
    y2 = y + h
    mx = max(2.0, img_w * margin_ratio)
    my = max(2.0, img_h * margin_ratio)
    return bool(x <= mx or y <= my or x2 >= (img_w - mx) or y2 >= (img_h - my))


def _compute_final_confidence(pred_score: float, update_alpha: float, hard_reject: bool) -> float:
    if hard_reject:
        return 0.0
    return float(np.clip(pred_score * update_alpha, 0.0, 1.0))


def tracking_step(
    model,
    template_input_t: torch.Tensor,
    image: Image.Image,
    current_box_xywh: np.ndarray,
    h_prev_list: Any,
    cfg,
    device: torch.device,
    reject_streak: int,
    accept_streak: int,
) -> TrackingStepResult:
    params = get_tracking_policy_params(cfg)
    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)

    img = ensure_pil_rgb(image)
    img_w, img_h = img.size

    adaptive_search_factor = params.base_search_factor
    if reject_streak > 0:
        adaptive_search_factor = min(
            params.max_search_factor,
            params.base_search_factor * (params.reject_recovery_search_gain ** min(reject_streak, 4)),
        )
    elif accept_streak >= 3:
        adaptive_search_factor = max(
            params.min_search_factor,
            params.base_search_factor * 0.95,
        )

    search_crop, crop_info = sample_target(
        img,
        current_box_xywh,
        search_area_factor=adaptive_search_factor,
        output_size=cfg.model.search_size,
    )
    search_t = preprocess_crop_to_model_tensor(search_crop, mean, std, device=device)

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

    pred_box_norm = pred_boxes_t[0]
    pred_score = float(pred_scores_t[0].sigmoid().item())

    raw_pred_box_xywh = map_pred_box_to_original(
        pred_box_norm_cxcywh=pred_box_norm,
        crop_info=crop_info,
        crop_size_out=cfg.model.search_size,
    )
    raw_pred_box_xywh = sanitize_box_xywh(raw_pred_box_xywh, img_w, img_h)

    motion_scale = compute_motion_and_scale(
        pred_box_xywh=raw_pred_box_xywh,
        prev_box_xywh=current_box_xywh,
    )
    allowed_shift = compute_allowed_shift(
        prev_box_xywh=current_box_xywh,
        crop_info=crop_info,
        max_center_shift_ratio=params.max_center_shift_ratio,
        max_center_shift_pixels=params.max_center_shift_pixels,
    )

    invalid_pred = (
        (not np.isfinite(raw_pred_box_xywh).all())
        or (not np.isfinite(pred_score))
        or (raw_pred_box_xywh[2] <= 0.0)
        or (raw_pred_box_xywh[3] <= 0.0)
    )

    shift_ratio = motion_scale["center_shift"] / max(allowed_shift, 1e-6)
    scale_ratio = motion_scale["scale_change"] / max(params.max_scale_change, 1e-6)
    near_border = _is_box_near_border(raw_pred_box_xywh, img_w, img_h)

    hard_reject = False
    reject_reason = "hard_reject"

    if invalid_pred:
        hard_reject = True
        reject_reason = "invalid_pred"
    elif pred_score < params.emergency_score_threshold:
        hard_reject = True
        reject_reason = "very_low_score"
    elif pred_score < params.score_threshold:
        if shift_ratio > 0.80:
            hard_reject = True
            reject_reason = "large_shift_low_score"
        elif scale_ratio > 1.00:
            hard_reject = True
            reject_reason = "large_scale_low_score"
        elif near_border and reject_streak > 0:
            hard_reject = True
            reject_reason = "border_low_score_after_reject"
    elif pred_score < (params.score_threshold + 0.10):
        if shift_ratio > 1.00:
            hard_reject = True
            reject_reason = "large_shift_mid_score"
        elif scale_ratio > 1.15:
            hard_reject = True
            reject_reason = "large_scale_mid_score"

    if reject_streak >= params.max_reject_streak_for_reset and pred_score < (params.score_threshold + 0.05):
        hard_reject = True
        reject_reason = "reject_streak_hold"

    if hard_reject:
        final_confidence = _compute_final_confidence(pred_score, 0.0, True)
        return TrackingStepResult(
            outputs=outputs,
            search_tensor=search_t.detach().squeeze(0).cpu(),
            search_crop_pil=search_crop,
            crop_info=crop_info,
            prev_box_crop_norm=prev_box_crop_norm_np,
            raw_pred_box_xywh=raw_pred_box_xywh,
            candidate_box_xywh=current_box_xywh.copy(),
            final_box_xywh=current_box_xywh.copy(),
            pred_score=pred_score,
            update_alpha=0.0,
            final_confidence=final_confidence,
            hard_reject=True,
            accept_update=False,
            reject_streak_next=reject_streak + 1,
            accept_streak_next=0,
            h_prev_list_next=h_prev_list,
            reason=reject_reason,
        )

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
        scale_change=motion_scale["scale_change"],
        max_scale_change=params.max_scale_change,
    )

    score_gate = _score_gate(
        score=pred_score,
        emergency_thr=params.emergency_score_threshold,
        accept_thr=params.score_threshold,
    )

    update_alpha = float(np.clip(base_alpha * motion_penalty, 0.05, 0.45))
    update_alpha *= float(0.20 + 0.80 * score_gate)

    if shift_ratio > 0.70:
        update_alpha *= 0.60
    if scale_ratio > 0.85:
        update_alpha *= 0.70
    if near_border:
        update_alpha *= 0.80

    update_alpha = float(np.clip(update_alpha, 0.03, 0.45))

    candidate_box_xywh = clamp_box_size_relative(
        box_xywh=raw_pred_box_xywh,
        ref_box_xywh=current_box_xywh,
        min_scale=params.size_clamp_min_scale,
        max_scale=params.size_clamp_max_scale,
        img_w=img_w,
        img_h=img_h,
    )
    candidate_box_xywh = sanitize_box_xywh(candidate_box_xywh, img_w, img_h)

    final_box_xywh = blend_boxes_xywh(current_box_xywh, candidate_box_xywh, update_alpha)
    final_box_xywh = sanitize_box_xywh(final_box_xywh, img_w, img_h)

    accept_update = pred_score >= params.score_threshold
    next_h = outputs.get("h_next_list", h_prev_list) if accept_update else h_prev_list
    final_confidence = _compute_final_confidence(pred_score, update_alpha, False)

    return TrackingStepResult(
        outputs=outputs,
        search_tensor=search_t.detach().squeeze(0).cpu(),
        search_crop_pil=search_crop,
        crop_info=crop_info,
        prev_box_crop_norm=prev_box_crop_norm_np,
        raw_pred_box_xywh=raw_pred_box_xywh,
        candidate_box_xywh=candidate_box_xywh,
        final_box_xywh=final_box_xywh,
        pred_score=pred_score,
        update_alpha=update_alpha,
        final_confidence=final_confidence,
        hard_reject=False,
        accept_update=accept_update,
        reject_streak_next=0 if accept_update else reject_streak + 1,
        accept_streak_next=accept_streak + 1 if accept_update else 0,
        h_prev_list_next=next_h,
        reason="accepted" if accept_update else "soft_update_low_score",
    )


def box_xywh_to_image_cxcywh_norm(
    box_xywh: np.ndarray,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    x, y, w, h = box_xywh.astype(np.float32)
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    out = np.array([cx / img_w, cy / img_h, w / img_w, h / img_h], dtype=np.float32)
    return np.clip(out, 0.0, 1.0)