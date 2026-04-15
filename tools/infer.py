# 4/14 ver1
""" from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from configs.default import get_config
from datasets.transforms import build_eval_transforms
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.bbox_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy, matched_box_iou
from utils.misc import ensure_dir, get_device


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def ensure_pil_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def open_image_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def cfg_get(cfg: Any, path: str, default: Any) -> Any:
    cur = cfg
    for key in path.split("."):
        if hasattr(cur, key):
            cur = getattr(cur, key)
        else:
            return default
    return cur


def resolve_test_param(cli_value: Any, code_default: Any, cfg: Any, cfg_path: str):
    if cli_value is not None:
        return cli_value
    if code_default is not None:
        return code_default
    return cfg_get(cfg, cfg_path, None)


def list_image_files(seq_dir: str) -> List[str]:
    files = []
    for name in sorted(os.listdir(seq_dir)):
        if name.lower().endswith(IMG_EXTS):
            files.append(os.path.join(seq_dir, name))
    return files


def load_gt_boxes(gt_path: str) -> Optional[np.ndarray]:
    if not os.path.isfile(gt_path):
        return None

    boxes = []
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            line = line.replace("\t", ",").replace(" ", ",")
            parts = [p for p in line.split(",") if p != ""]
            if len(parts) < 4:
                continue
            x, y, w, h = map(float, parts[:4])
            boxes.append([x, y, w, h])

    if len(boxes) == 0:
        return None

    return np.array(boxes, dtype=np.float32)


def save_video_from_frames(frame_paths: List[str], save_path: str, fps: int = 15) -> None:
    if len(frame_paths) == 0:
        return

    first = cv2.imread(frame_paths[0])
    if first is None:
        return

    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))

    for p in frame_paths:
        frame = cv2.imread(p)
        if frame is None:
            continue
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)

    writer.release()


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


def xywh_to_xyxy_np(box: np.ndarray) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_xywh_np(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


def box_center_xywh_np(box: np.ndarray) -> Tuple[float, float]:
    x, y, w, h = box.astype(np.float32)
    return float(x + 0.5 * w), float(y + 0.5 * h)


def cxcywh_norm_to_xyxy_pixel(box_cxcywh: torch.Tensor, size: int) -> np.ndarray:
    box_xyxy = box_cxcywh_to_xyxy(box_cxcywh.unsqueeze(0)).squeeze(0) * size
    return box_xyxy.detach().cpu().numpy().astype(np.float32)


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
    allowed_by_crop = float(crop_info["crop_size"]) * 0.25
    allowed = max(16.0, allowed_by_obj)
    allowed = min(allowed, allowed_by_crop, max_center_shift_pixels)
    return float(max(16.0, allowed))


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
    shift_penalty = 1.0 / (1.0 + max(0.0, shift_ratio - 1.0) * 1.5)

    scale_ratio = scale_change / max(max_scale_change, 1e-6)
    scale_penalty = 1.0 / (1.0 + max(0.0, scale_ratio - 1.0) * 1.5)

    return float(np.clip(shift_penalty * scale_penalty, 0.10, 1.0))


def draw_frame_result(
    image: Image.Image,
    pred_box_xywh: np.ndarray,
    gt_box_xywh: Optional[np.ndarray],
    frame_id: int,
    score: float,
    save_path: str,
    update_alpha: float,
    reason: str,
) -> None:
    image = ensure_pil_rgb(image)
    draw = ImageDraw.Draw(image)

    pred_xyxy = xywh_to_xyxy_np(pred_box_xywh)
    draw.rectangle([float(v) for v in pred_xyxy.tolist()], outline=(255, 0, 0), width=3)

    if gt_box_xywh is not None:
        gt_xyxy = xywh_to_xyxy_np(gt_box_xywh)
        draw.rectangle([float(v) for v in gt_xyxy.tolist()], outline=(0, 255, 0), width=3)

        pred_t = torch.tensor(pred_box_xywh, dtype=torch.float32).unsqueeze(0)
        gt_t = torch.tensor(gt_box_xywh, dtype=torch.float32).unsqueeze(0)
        iou = matched_box_iou(box_xywh_to_xyxy(pred_t), box_xywh_to_xyxy(gt_t))[0].item()
        text = f"Frame {frame_id:04d} | Score={score:.3f} | IoU={iou:.3f} | alpha={update_alpha:.3f} | {reason}"
    else:
        text = f"Frame {frame_id:04d} | Score={score:.3f} | alpha={update_alpha:.3f} | {reason}"

    draw.text((5, 5), text, fill=(255, 255, 0))
    image.save(save_path)


class InferenceTracker:
    def __init__(self, model, cfg, device: torch.device) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device

        self.template_memory: List[torch.Tensor] = []
        self.latest_template_pil: Optional[Image.Image] = None
        self.h_prev_list = None
        self.current_box_xywh: Optional[np.ndarray] = None
        self.last_good_box_xywh: Optional[np.ndarray] = None
        self.reject_streak = 0
        self.accept_streak = 0

    def make_template_tensor(self) -> torch.Tensor:
        if len(self.template_memory) == 0:
            raise RuntimeError("template_memory is empty")
        if len(self.template_memory) == 1:
            return self.template_memory[0]
        return torch.stack(self.template_memory, dim=1)

    def set_initial_template(self, template_tensor: torch.Tensor, template_pil: Image.Image) -> None:
        max_templates = int(self.cfg.data.num_templates)
        self.template_memory = [template_tensor.clone() for _ in range(max_templates)]
        self.latest_template_pil = ensure_pil_rgb(template_pil.copy())

    def update_template_memory(self, new_template: torch.Tensor, new_template_pil: Image.Image) -> None:
        max_templates = int(self.cfg.data.num_templates)
        self.template_memory.append(new_template)
        if len(self.template_memory) > max_templates:
            self.template_memory = self.template_memory[-max_templates:]
        self.latest_template_pil = ensure_pil_rgb(new_template_pil.copy())


@torch.no_grad()
def run_sequence_inference(
    model,
    cfg,
    seq_dir: str,
    checkpoint_path: str,
    save_dir: str,
    device: torch.device,
    fps: int = 15,
    save_video: bool = True,
    override: Optional[Dict[str, Any]] = None,
):
    override = override or {}

    ensure_dir(save_dir)
    frame_vis_dir = os.path.join(save_dir, "frames")
    ensure_dir(frame_vis_dir)

    image_paths = list_image_files(seq_dir)
    if len(image_paths) == 0:
        raise RuntimeError(f"No image files found in {seq_dir}")

    gt_path = os.path.join(seq_dir, "groundtruth.txt")
    gt_boxes = load_gt_boxes(gt_path)
    if gt_boxes is None or len(gt_boxes) == 0:
        raise RuntimeError("groundtruth.txt is required for initializing first template.")

    eval_tf = build_eval_transforms(cfg)

    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        loaded_epoch = ckpt.get("epoch", None)
    else:
        model.load_state_dict(ckpt, strict=True)
        loaded_epoch = None

    model.eval()
    tracker = InferenceTracker(model=model, cfg=cfg, device=device)

    base_search_factor = float(resolve_test_param(
        override.get("base_search_factor"), None, cfg, "test.search_factor"
    ))
    min_search_factor = float(resolve_test_param(
        override.get("min_search_factor"), max(2.0, base_search_factor * 0.9), cfg, "test.min_search_factor"
    ))
    max_search_factor = float(resolve_test_param(
        override.get("max_search_factor"), max(base_search_factor, base_search_factor * 1.6), cfg, "test.max_search_factor"
    ))

    score_threshold = float(resolve_test_param(
        override.get("score_threshold"), 0.25, cfg, "test.accept_score_threshold"
    ))
    emergency_score_threshold = float(resolve_test_param(
        override.get("emergency_score_threshold"), 0.05, cfg, "test.emergency_score_threshold"
    ))
    template_update_score_threshold = float(resolve_test_param(
        override.get("template_update_score_threshold"), 0.35, cfg, "test.template_update_score_threshold"
    ))

    max_center_shift_ratio = float(resolve_test_param(
        override.get("max_center_shift_ratio"), 2.5, cfg, "test.max_center_shift_ratio"
    ))
    max_center_shift_pixels = float(resolve_test_param(
        override.get("max_center_shift_pixels"), 160.0, cfg, "test.max_center_shift_pixels"
    ))
    max_scale_change = float(resolve_test_param(
        override.get("max_scale_change"), 2.2, cfg, "test.max_scale_change"
    ))

    smooth_alpha = float(resolve_test_param(
        override.get("smooth_alpha"), 0.65, cfg, "test.smooth_alpha"
    ))
    size_clamp_min_scale = float(resolve_test_param(
        override.get("size_clamp_min_scale"), 0.50, cfg, "test.size_clamp_min_scale"
    ))
    size_clamp_max_scale = float(resolve_test_param(
        override.get("size_clamp_max_scale"), 2.00, cfg, "test.size_clamp_max_scale"
    ))
    template_update_interval = int(resolve_test_param(
        override.get("template_update_interval"), 5, cfg, "test.template_update_interval"
    ))
    reject_recovery_search_gain = float(resolve_test_param(
        override.get("reject_recovery_search_gain"), 1.15, cfg, "test.reject_recovery_search_gain"
    ))
    max_reject_streak_for_reset = int(resolve_test_param(
        override.get("max_reject_streak_for_reset"), 5, cfg, "test.max_reject_streak_for_reset"
    ))

    use_confidence_weighted_update = bool(cfg_get(cfg, "test.use_confidence_weighted_update", True))
    confidence_low = float(cfg_get(cfg, "test.confidence_low", 0.20))
    confidence_high = float(cfg_get(cfg, "test.confidence_high", 0.70))
    alpha_low = float(cfg_get(cfg, "test.alpha_low", 0.35))
    alpha_high = float(cfg_get(cfg, "test.alpha_high", 0.85))

    first_img = open_image_rgb(image_paths[0])
    first_w, first_h = first_img.size
    init_box_xywh = sanitize_box_xywh(gt_boxes[0].copy(), first_w, first_h)

    template_crop, _ = sample_target(
        first_img,
        init_box_xywh,
        search_area_factor=cfg.data.template_factor,
        output_size=cfg.model.template_size,
    )
    template_crop = ensure_pil_rgb(template_crop)

    template_t, _ = eval_tf(template_crop, template_crop)
    template_t = template_t.unsqueeze(0).to(device)

    tracker.set_initial_template(template_t, template_crop)
    tracker.h_prev_list = None
    tracker.current_box_xywh = init_box_xywh.copy()
    tracker.last_good_box_xywh = init_box_xywh.copy()

    pred_boxes_all: List[np.ndarray] = [tracker.current_box_xywh.copy()]
    vis_paths: List[str] = []
    debug_records: List[Dict[str, Any]] = []

    first_vis_path = os.path.join(frame_vis_dir, "00000001.jpg")
    draw_frame_result(
        image=first_img.copy(),
        pred_box_xywh=tracker.current_box_xywh,
        gt_box_xywh=gt_boxes[0],
        frame_id=1,
        score=1.0,
        save_path=first_vis_path,
        update_alpha=1.0,
        reason="init_gt",
    )
    vis_paths.append(first_vis_path)

    for idx in range(1, len(image_paths)):
        img = open_image_rgb(image_paths[idx])
        img_w, img_h = img.size

        prev_box_xywh = tracker.current_box_xywh.copy()

        adaptive_search_factor = base_search_factor
        if tracker.reject_streak > 0:
            adaptive_search_factor = min(
                max_search_factor,
                base_search_factor * (reject_recovery_search_gain ** min(tracker.reject_streak, 6)),
            )
        elif tracker.accept_streak >= 3:
            adaptive_search_factor = max(min_search_factor, base_search_factor * 0.95)

        search_crop, crop_info = sample_target(
            img,
            prev_box_xywh,
            search_area_factor=adaptive_search_factor,
            output_size=cfg.model.search_size,
        )
        search_crop = ensure_pil_rgb(search_crop)

        if tracker.latest_template_pil is None:
            raise RuntimeError("latest_template_pil is None")

        _, search_t = eval_tf(tracker.latest_template_pil, search_crop)
        template_tensor = tracker.make_template_tensor().to(device)
        search_t = search_t.unsqueeze(0).to(device)

        prev_box_crop_norm_np = box_xywh_to_crop_cxcywh_norm(prev_box_xywh, crop_info)
        prev_box_crop_norm = torch.from_numpy(prev_box_crop_norm_np).unsqueeze(0).to(device=device, dtype=torch.float32)

        outputs = model(
            template=template_tensor,
            search=search_t,
            h_prev_list=tracker.h_prev_list,
            prev_box=prev_box_crop_norm,
            return_aux=False,
        )

        pred_box_norm = outputs["pred_boxes"][0]
        pred_score = float(outputs["pred_scores"][0].sigmoid().item())

        raw_pred_box_xywh = map_pred_box_to_original(
            pred_box_norm_cxcywh=pred_box_norm,
            crop_info=crop_info,
            crop_size_out=cfg.model.search_size,
        )
        raw_pred_box_xywh = sanitize_box_xywh(raw_pred_box_xywh, img_w, img_h)

        motion_scale = compute_motion_and_scale(
            pred_box_xywh=raw_pred_box_xywh,
            prev_box_xywh=prev_box_xywh,
        )
        allowed_shift = compute_allowed_shift(
            prev_box_xywh=prev_box_xywh,
            crop_info=crop_info,
            max_center_shift_ratio=max_center_shift_ratio,
            max_center_shift_pixels=max_center_shift_pixels,
        )

        invalid_pred = (
            (not np.isfinite(raw_pred_box_xywh).all())
            or (not np.isfinite(pred_score))
            or (raw_pred_box_xywh[2] <= 0.0)
            or (raw_pred_box_xywh[3] <= 0.0)
        )

        if invalid_pred or pred_score < emergency_score_threshold:
            tracker.reject_streak += 1
            tracker.accept_streak = 0
            tracker.current_box_xywh = prev_box_xywh.copy()
            update_alpha = 0.0
            reason = "reject_invalid_or_very_low_score"
        else:
            base_alpha = smooth_alpha
            if use_confidence_weighted_update:
                base_alpha = confidence_to_alpha(
                    score=pred_score,
                    low=confidence_low,
                    high=confidence_high,
                    alpha_low=alpha_low,
                    alpha_high=alpha_high,
                )

            motion_penalty = soft_motion_penalty(
                center_shift=motion_scale["center_shift"],
                allowed_shift=allowed_shift,
                scale_change=motion_scale["scale_change"],
                max_scale_change=max_scale_change,
            )

            update_alpha = float(np.clip(base_alpha * motion_penalty, 0.15, 0.95))

            candidate_box_xywh = clamp_box_size_relative(
                box_xywh=raw_pred_box_xywh,
                ref_box_xywh=prev_box_xywh,
                min_scale=size_clamp_min_scale,
                max_scale=max_scale_change if size_clamp_max_scale is None else size_clamp_max_scale,
                img_w=img_w,
                img_h=img_h,
            )
            candidate_box_xywh = sanitize_box_xywh(candidate_box_xywh, img_w, img_h)

            final_box_xywh = blend_boxes_xywh(prev_box_xywh, candidate_box_xywh, update_alpha)
            final_box_xywh = sanitize_box_xywh(final_box_xywh, img_w, img_h)

            if (
                tracker.reject_streak >= max_reject_streak_for_reset
                and pred_score < score_threshold
            ):
                tracker.current_box_xywh = prev_box_xywh.copy()
                tracker.reject_streak += 1
                tracker.accept_streak = 0
                update_alpha = 0.0
                reason = "hold_after_long_reject"
            else:
                tracker.current_box_xywh = final_box_xywh
                tracker.h_prev_list = outputs.get("h_next_list", tracker.h_prev_list)

                if pred_score >= score_threshold:
                    tracker.accept_streak += 1
                    tracker.reject_streak = 0
                    tracker.last_good_box_xywh = tracker.current_box_xywh.copy()
                    reason = "accepted"
                else:
                    tracker.accept_streak = 0
                    tracker.reject_streak += 1
                    reason = "soft_update_low_score"

        pred_boxes_all.append(tracker.current_box_xywh.copy())

        if (
            pred_score >= template_update_score_threshold
            and tracker.reject_streak == 0
            and template_update_interval > 0
            and (idx % template_update_interval) == 0
        ):
            new_template_crop, _ = sample_target(
                img,
                tracker.current_box_xywh,
                search_area_factor=cfg.data.template_factor,
                output_size=cfg.model.template_size,
            )
            new_template_crop = ensure_pil_rgb(new_template_crop)
            new_template_t, _ = eval_tf(new_template_crop, new_template_crop)
            new_template_t = new_template_t.unsqueeze(0).to(device)
            tracker.update_template_memory(new_template_t, new_template_crop)

        gt_box = gt_boxes[idx] if idx < len(gt_boxes) else None
        vis_path = os.path.join(frame_vis_dir, f"{idx + 1:08d}.jpg")
        draw_frame_result(
            image=img.copy(),
            pred_box_xywh=tracker.current_box_xywh,
            gt_box_xywh=gt_box,
            frame_id=idx + 1,
            score=pred_score,
            save_path=vis_path,
            update_alpha=update_alpha,
            reason=reason,
        )
        vis_paths.append(vis_path)

        debug_records.append({
            "frame_id": idx + 1,
            "score": float(pred_score),
            "reason": reason,
            "update_alpha": float(update_alpha),
            "prev_box_crop_norm": prev_box_crop_norm_np.tolist(),
            "raw_pred_box_xywh": raw_pred_box_xywh.tolist(),
            "final_box_xywh": tracker.current_box_xywh.tolist(),
            "prev_box_xywh": prev_box_xywh.tolist(),
            "center_shift": float(motion_scale["center_shift"]),
            "allowed_shift": float(allowed_shift),
            "scale_change": float(motion_scale["scale_change"]),
            "adaptive_search_factor": float(adaptive_search_factor),
            "reject_streak": int(tracker.reject_streak),
            "accept_streak": int(tracker.accept_streak),
            "crop_info": crop_info,
        })

        print(
            f"[Infer] Frame {idx+1:04d}/{len(image_paths):04d} | "
            f"Score {pred_score:.4f} | "
            f"Alpha {update_alpha:.3f} | "
            f"Reason {reason} | "
            f"Shift {motion_scale['center_shift']:.2f}/{allowed_shift:.2f} | "
            f"ScaleChange {motion_scale['scale_change']:.3f} | "
            f"SearchFactor {adaptive_search_factor:.2f} | "
            f"RejectStreak {tracker.reject_streak}"
        )

    result_txt = os.path.join(save_dir, "pred_bboxes.txt")
    with open(result_txt, "w", encoding="utf-8") as f:
        for box in pred_boxes_all:
            f.write(",".join([f"{float(v):.4f}" for v in box.tolist()]) + "\n")

    result = {
        "sequence_dir": seq_dir,
        "checkpoint": checkpoint_path,
        "loaded_epoch": loaded_epoch,
        "num_frames": len(image_paths),
        "result_txt": result_txt,
        "base_search_factor": base_search_factor,
        "min_search_factor": min_search_factor,
        "max_search_factor": max_search_factor,
        "score_threshold": score_threshold,
        "emergency_score_threshold": emergency_score_threshold,
        "template_update_score_threshold": template_update_score_threshold,
        "max_center_shift_ratio": max_center_shift_ratio,
        "max_center_shift_pixels": max_center_shift_pixels,
        "max_scale_change": max_scale_change,
        "smooth_alpha": smooth_alpha,
        "size_clamp_min_scale": size_clamp_min_scale,
        "size_clamp_max_scale": size_clamp_max_scale,
        "template_update_interval": template_update_interval,
        "reject_recovery_search_gain": reject_recovery_search_gain,
        "max_reject_streak_for_reset": max_reject_streak_for_reset,
        "override": override,
    }

    if gt_boxes is not None and len(gt_boxes) == len(pred_boxes_all):
        pred_t = torch.tensor(np.stack(pred_boxes_all), dtype=torch.float32)
        gt_t = torch.tensor(gt_boxes, dtype=torch.float32)
        iou = matched_box_iou(box_xywh_to_xyxy(pred_t), box_xywh_to_xyxy(gt_t))
        mean_iou = iou.mean().item()
        result["mean_iou"] = mean_iou
        print(f"[Infer] Mean IoU: {mean_iou:.4f}")

    if save_video:
        video_path = os.path.join(save_dir, "tracking_result.mp4")
        save_video_from_frames(vis_paths, video_path, fps=fps)
        result["video_path"] = video_path

    result_json = os.path.join(save_dir, "infer_result.json")
    with open(result_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    debug_json = os.path.join(save_dir, "infer_debug.json")
    with open(debug_json, "w", encoding="utf-8") as f:
        json.dump(debug_records, f, indent=2)

    print(f"[Saved] {result_txt}")
    print(f"[Saved] {result_json}")
    print(f"[Saved] {debug_json}")
    if save_video:
        print(f"[Saved] {result['video_path']}")

    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint path")
    parser.add_argument("--sequence_dir", type=str, required=True, help="path to one GOT-10K style sequence directory")
    parser.add_argument("--output_subdir", type=str, default="infer", help="subdir under experiment dir")
    parser.add_argument("--fps", type=int, default=15, help="saved video fps")
    parser.add_argument("--no_video", action="store_true", help="disable mp4 saving")

    parser.add_argument("--base_search_factor", type=float, default=None)
    parser.add_argument("--min_search_factor", type=float, default=None)
    parser.add_argument("--max_search_factor", type=float, default=None)
    parser.add_argument("--score_threshold", type=float, default=None)
    parser.add_argument("--emergency_score_threshold", type=float, default=None)
    parser.add_argument("--template_update_score_threshold", type=float, default=None)
    parser.add_argument("--max_center_shift_ratio", type=float, default=None)
    parser.add_argument("--max_center_shift_pixels", type=float, default=None)
    parser.add_argument("--max_scale_change", type=float, default=None)
    parser.add_argument("--smooth_alpha", type=float, default=None)
    parser.add_argument("--size_clamp_min_scale", type=float, default=None)
    parser.add_argument("--size_clamp_max_scale", type=float, default=None)
    parser.add_argument("--template_update_interval", type=int, default=None)
    parser.add_argument("--reject_recovery_search_gain", type=float, default=None)
    parser.add_argument("--max_reject_streak_for_reset", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = get_config()
    device = get_device()

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    out_dir = os.path.join(
        exp_dir,
        args.output_subdir,
        os.path.basename(os.path.normpath(args.sequence_dir)),
    )
    ensure_dir(out_dir)

    checkpoint_path = args.checkpoint.strip()
    if checkpoint_path == "":
        checkpoint_path = os.path.join(exp_dir, "checkpoints", "best_online.pth")
        if not os.path.isfile(checkpoint_path):
            checkpoint_path = os.path.join(exp_dir, "checkpoints", "best.pth")

    override = {
        "base_search_factor": args.base_search_factor,
        "min_search_factor": args.min_search_factor,
        "max_search_factor": args.max_search_factor,
        "score_threshold": args.score_threshold,
        "emergency_score_threshold": args.emergency_score_threshold,
        "template_update_score_threshold": args.template_update_score_threshold,
        "max_center_shift_ratio": args.max_center_shift_ratio,
        "max_center_shift_pixels": args.max_center_shift_pixels,
        "max_scale_change": args.max_scale_change,
        "smooth_alpha": args.smooth_alpha,
        "size_clamp_min_scale": args.size_clamp_min_scale,
        "size_clamp_max_scale": args.size_clamp_max_scale,
        "template_update_interval": args.template_update_interval,
        "reject_recovery_search_gain": args.reject_recovery_search_gain,
        "max_reject_streak_for_reset": args.max_reject_streak_for_reset,
    }

    model = build_smtrack_sair_from_config(cfg).to(device)

    result = run_sequence_inference(
        model=model,
        cfg=cfg,
        seq_dir=args.sequence_dir,
        checkpoint_path=checkpoint_path,
        save_dir=out_dir,
        device=device,
        fps=args.fps,
        save_video=(not args.no_video),
        override=override,
    )

    print("\nInference completed.")
    for k, v in result.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main() """

# python e:/SMTrack_v2/tools/infer.py --sequence_dir E:/SMTrack_v2/data/GOT10K/train/GOT-10k_Train_000005


# ver2 train&infer 1:1 matching
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from configs.default import get_config
from models.smtrack_sair import build_smtrack_sair_from_config
from tools.tracking_step import (
    ensure_pil_rgb,
    preprocess_crop_to_model_tensor,
    sample_target,
    tracking_step,
    xywh_to_xyxy_np,
    get_tracking_policy_params,
)
from utils.bbox_ops import box_xywh_to_xyxy, matched_box_iou
from utils.misc import ensure_dir, get_device


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def open_image_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def list_image_files(seq_dir: str) -> List[str]:
    files = []
    for name in sorted(os.listdir(seq_dir)):
        if name.lower().endswith(IMG_EXTS):
            files.append(os.path.join(seq_dir, name))
    return files


def load_gt_boxes(gt_path: str) -> Optional[np.ndarray]:
    if not os.path.isfile(gt_path):
        return None

    boxes = []
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            line = line.replace("\t", ",").replace(" ", ",")
            parts = [p for p in line.split(",") if p != ""]
            if len(parts) < 4:
                continue
            x, y, w, h = map(float, parts[:4])
            boxes.append([x, y, w, h])

    if len(boxes) == 0:
        return None
    return np.array(boxes, dtype=np.float32)


def save_video_from_frames(frame_paths: List[str], save_path: str, fps: int = 15) -> None:
    if len(frame_paths) == 0:
        return

    first = cv2.imread(frame_paths[0])
    if first is None:
        return

    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))

    for p in frame_paths:
        frame = cv2.imread(p)
        if frame is None:
            continue
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)

    writer.release()


def draw_frame_result(
    image: Image.Image,
    pred_box_xywh: np.ndarray,
    gt_box_xywh: Optional[np.ndarray],
    frame_id: int,
    score_raw: float,
    final_conf: float,
    save_path: str,
    update_alpha: float,
    reason: str,
) -> None:
    image = ensure_pil_rgb(image)
    draw = ImageDraw.Draw(image)

    pred_xyxy = xywh_to_xyxy_np(pred_box_xywh)
    draw.rectangle([float(v) for v in pred_xyxy.tolist()], outline=(255, 0, 0), width=3)

    if gt_box_xywh is not None:
        gt_xyxy = xywh_to_xyxy_np(gt_box_xywh)
        draw.rectangle([float(v) for v in gt_xyxy.tolist()], outline=(0, 255, 0), width=3)

        pred_t = torch.tensor(pred_box_xywh, dtype=torch.float32).unsqueeze(0)
        gt_t = torch.tensor(gt_box_xywh, dtype=torch.float32).unsqueeze(0)
        iou = matched_box_iou(box_xywh_to_xyxy(pred_t), box_xywh_to_xyxy(gt_t))[0].item()
        text = (
            f"Frame {frame_id:04d} | ScoreRaw={score_raw:.3f} | FinalConf={final_conf:.3f} | "
            f"IoU={iou:.3f} | alpha={update_alpha:.3f} | {reason}"
        )
    else:
        text = (
            f"Frame {frame_id:04d} | ScoreRaw={score_raw:.3f} | FinalConf={final_conf:.3f} | "
            f"alpha={update_alpha:.3f} | {reason}"
        )

    draw.text((5, 5), text, fill=(255, 255, 0))
    image.save(save_path)


class InferenceTracker:
    def __init__(self, model, cfg, device: torch.device) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device

        self.template_memory: List[torch.Tensor] = []
        self.h_prev_list = None
        self.current_box_xywh: Optional[np.ndarray] = None
        self.reject_streak = 0
        self.accept_streak = 0

    def make_template_tensor(self) -> torch.Tensor:
        if len(self.template_memory) == 0:
            raise RuntimeError("template_memory is empty")
        if len(self.template_memory) == 1:
            return self.template_memory[0]
        return torch.stack(self.template_memory, dim=1)

    def set_initial_template(self, template_tensor: torch.Tensor) -> None:
        max_templates = int(self.cfg.data.num_templates)
        self.template_memory = [template_tensor.clone() for _ in range(max_templates)]

    def update_template_memory(self, new_template: torch.Tensor) -> None:
        max_templates = int(self.cfg.data.num_templates)
        self.template_memory.append(new_template)
        if len(self.template_memory) > max_templates:
            self.template_memory = self.template_memory[-max_templates:]


@torch.no_grad()
def run_sequence_inference(
    model,
    cfg,
    seq_dir: str,
    checkpoint_path: str,
    save_dir: str,
    device: torch.device,
    fps: int = 15,
    save_video: bool = True,
):
    ensure_dir(save_dir)
    frame_vis_dir = os.path.join(save_dir, "frames")
    ensure_dir(frame_vis_dir)

    image_paths = list_image_files(seq_dir)
    if len(image_paths) == 0:
        raise RuntimeError(f"No image files found in {seq_dir}")

    gt_path = os.path.join(seq_dir, "groundtruth.txt")
    gt_boxes = load_gt_boxes(gt_path)
    if gt_boxes is None or len(gt_boxes) == 0:
        raise RuntimeError("groundtruth.txt is required for initializing the first box.")

    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        loaded_epoch = ckpt.get("epoch", None)
    else:
        model.load_state_dict(ckpt, strict=True)
        loaded_epoch = None

    model.eval()
    tracker = InferenceTracker(model=model, cfg=cfg, device=device)
    params = get_tracking_policy_params(cfg)

    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)

    first_img = open_image_rgb(image_paths[0])
    first_box = gt_boxes[0].copy()

    template_crop, _ = sample_target(
        first_img,
        first_box,
        search_area_factor=cfg.data.template_factor,
        output_size=cfg.model.template_size,
    )
    template_t = preprocess_crop_to_model_tensor(template_crop, mean, std, device=device)

    tracker.set_initial_template(template_t)
    tracker.current_box_xywh = first_box.copy()

    pred_boxes_all: List[np.ndarray] = [tracker.current_box_xywh.copy()]
    vis_paths: List[str] = []
    debug_records: List[Dict[str, Any]] = []

    first_vis_path = os.path.join(frame_vis_dir, "00000001.jpg")
    draw_frame_result(
        image=first_img.copy(),
        pred_box_xywh=tracker.current_box_xywh,
        gt_box_xywh=gt_boxes[0],
        frame_id=1,
        score_raw=1.0,
        final_conf=1.0,
        save_path=first_vis_path,
        update_alpha=1.0,
        reason="init_gt",
    )
    vis_paths.append(first_vis_path)

    for idx in range(1, len(image_paths)):
        img = open_image_rgb(image_paths[idx])

        template_input_t = tracker.make_template_tensor().to(device)

        step_result = tracking_step(
            model=model,
            template_input_t=template_input_t,
            image=img,
            current_box_xywh=tracker.current_box_xywh,
            h_prev_list=tracker.h_prev_list,
            cfg=cfg,
            device=device,
            reject_streak=tracker.reject_streak,
            accept_streak=tracker.accept_streak,
        )

        tracker.current_box_xywh = step_result.final_box_xywh.copy()
        tracker.h_prev_list = step_result.h_prev_list_next
        tracker.reject_streak = step_result.reject_streak_next
        tracker.accept_streak = step_result.accept_streak_next

        pred_boxes_all.append(tracker.current_box_xywh.copy())

        if (
            step_result.pred_score >= params.template_update_score_threshold
            and tracker.reject_streak == 0
            and params.template_update_interval > 0
            and (idx % params.template_update_interval) == 0
        ):
            new_template_crop, _ = sample_target(
                img,
                tracker.current_box_xywh,
                search_area_factor=cfg.data.template_factor,
                output_size=cfg.model.template_size,
            )
            new_template_t = preprocess_crop_to_model_tensor(new_template_crop, mean, std, device=device)
            tracker.update_template_memory(new_template_t)

        gt_box = gt_boxes[idx] if idx < len(gt_boxes) else None
        vis_path = os.path.join(frame_vis_dir, f"{idx + 1:08d}.jpg")
        draw_frame_result(
            image=img.copy(),
            pred_box_xywh=tracker.current_box_xywh,
            gt_box_xywh=gt_box,
            frame_id=idx + 1,
            score_raw=step_result.pred_score,
            final_conf=step_result.final_confidence,
            save_path=vis_path,
            update_alpha=step_result.update_alpha,
            reason=step_result.reason,
        )
        vis_paths.append(vis_path)

        debug_records.append({
            "frame_id": idx + 1,
            "score_raw": float(step_result.pred_score),
            "final_confidence": float(step_result.final_confidence),
            "reason": step_result.reason,
            "update_alpha": float(step_result.update_alpha),
            "prev_box_crop_norm": step_result.prev_box_crop_norm.tolist(),
            "raw_pred_box_xywh": step_result.raw_pred_box_xywh.tolist(),
            "candidate_box_xywh": step_result.candidate_box_xywh.tolist(),
            "final_box_xywh": step_result.final_box_xywh.tolist(),
            "crop_info": step_result.crop_info,
            "reject_streak": int(tracker.reject_streak),
            "accept_streak": int(tracker.accept_streak),
        })

        print(
            f"[Infer] Frame {idx+1:04d}/{len(image_paths):04d} | "
            f"ScoreRaw {step_result.pred_score:.4f} | "
            f"Alpha {step_result.update_alpha:.3f} | "
            f"FinalConf {step_result.final_confidence:.4f} | "
            f"Reason {step_result.reason} | "
            f"RejectStreak {tracker.reject_streak}"
        )

    result_txt = os.path.join(save_dir, "pred_bboxes.txt")
    with open(result_txt, "w", encoding="utf-8") as f:
        for box in pred_boxes_all:
            f.write(",".join([f"{float(v):.4f}" for v in box.tolist()]) + "\n")

    result = {
        "sequence_dir": seq_dir,
        "checkpoint": checkpoint_path,
        "loaded_epoch": loaded_epoch,
        "num_frames": len(image_paths),
        "result_txt": result_txt,
    }

    if gt_boxes is not None and len(gt_boxes) == len(pred_boxes_all):
        pred_t = torch.tensor(np.stack(pred_boxes_all), dtype=torch.float32)
        gt_t = torch.tensor(gt_boxes, dtype=torch.float32)
        iou = matched_box_iou(box_xywh_to_xyxy(pred_t), box_xywh_to_xyxy(gt_t))
        result["mean_iou"] = float(iou.mean().item())
        print(f"[Infer] Mean IoU: {result['mean_iou']:.4f}")

    if save_video:
        video_path = os.path.join(save_dir, "tracking_result.mp4")
        save_video_from_frames(vis_paths, video_path, fps=fps)
        result["video_path"] = video_path

    with open(os.path.join(save_dir, "infer_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(save_dir, "infer_debug.json"), "w", encoding="utf-8") as f:
        json.dump(debug_records, f, indent=2)

    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint path")
    parser.add_argument("--sequence_dir", type=str, required=True, help="GOT-10K style sequence directory")
    parser.add_argument("--output_subdir", type=str, default="infer", help="subdir under experiment dir")
    parser.add_argument("--fps", type=int, default=15, help="saved video fps")
    parser.add_argument("--no_video", action="store_true", help="disable mp4 saving")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = get_config()
    device = get_device()

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    out_dir = os.path.join(
        exp_dir,
        args.output_subdir,
        os.path.basename(os.path.normpath(args.sequence_dir)),
    )
    ensure_dir(out_dir)

    checkpoint_path = args.checkpoint.strip()
    if checkpoint_path == "":
        checkpoint_path = os.path.join(exp_dir, "checkpoints", "best_online.pth")
        if not os.path.isfile(checkpoint_path):
            checkpoint_path = os.path.join(exp_dir, "checkpoints", "best.pth")

    model = build_smtrack_sair_from_config(cfg).to(device)

    result = run_sequence_inference(
        model=model,
        cfg=cfg,
        seq_dir=args.sequence_dir,
        checkpoint_path=checkpoint_path,
        save_dir=out_dir,
        device=device,
        fps=args.fps,
        save_video=(not args.no_video),
    )

    print("\nInference completed.")
    for k, v in result.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()