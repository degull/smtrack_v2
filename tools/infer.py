from __future__ import annotations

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


# =========================================================
# RGB-safe image utils
# =========================================================
def ensure_pil_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def open_image_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


# =========================================================
# Config helper
# =========================================================
def cfg_get(cfg: Any, path: str, default: Any) -> Any:
    cur = cfg
    for key in path.split("."):
        if hasattr(cur, key):
            cur = getattr(cur, key)
        else:
            return default
    return cur


# =========================================================
# IO utils
# =========================================================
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
        if frame.shape[0] != h or frame.shape[1] != w:
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)

    writer.release()


# =========================================================
# Box utils
# =========================================================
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
    x, y, w, h = box_xywh.astype(np.float32)
    _, _, prev_w, prev_h = ref_box_xywh.astype(np.float32)

    prev_w = max(prev_w, 1.0)
    prev_h = max(prev_h, 1.0)

    min_w = prev_w * min_scale
    max_w = prev_w * max_scale
    min_h = prev_h * min_scale
    max_h = prev_h * max_scale

    cx, cy = box_center_xywh_np(box_xywh)

    w = float(np.clip(w, min_w, max_w))
    h = float(np.clip(h, min_h, max_h))

    x = cx - 0.5 * w
    y = cy - 0.5 * h

    out = np.array([x, y, w, h], dtype=np.float32)
    out = sanitize_box_xywh(out, img_w, img_h)
    return out


# =========================================================
# Crop utils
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

    box_xyxy = clip_box_xyxy_np(
        np.array([x1, y1, x2, y2], dtype=np.float32),
        orig_w,
        orig_h,
    )
    return xyxy_to_xywh_np(box_xyxy)


# =========================================================
# Reject / clamp / smoothing logic
# =========================================================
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
    max_center_shift = float(crop_info["crop_size"]) * 0.3

    scale_change_w = max(pred_w / prev_w, prev_w / pred_w)
    scale_change_h = max(pred_h / prev_h, prev_h / pred_h)
    scale_change = max(scale_change_w, scale_change_h)

    return {
        "center_shift": float(center_shift),
        "max_center_shift": float(max_center_shift),
        "scale_change": float(scale_change),
    }


def should_reject_prediction(
    pred_box_xywh: np.ndarray,
    prev_box_xywh: np.ndarray,
    pred_score: float,
    crop_info: Dict[str, float],
    img_size: Tuple[int, int],
    score_threshold: float,
    max_center_shift_ratio: float,
    reject_edge_sticky: bool,
    reject_edge_score_threshold: float,
) -> Tuple[bool, Dict[str, Any]]:
    img_w, img_h = img_size
    pred_box_xywh = sanitize_box_xywh(pred_box_xywh, img_w, img_h)
    prev_box_xywh = sanitize_box_xywh(prev_box_xywh, img_w, img_h)

    pred_cx, pred_cy = box_center_xywh_np(pred_box_xywh)
    prev_cx, prev_cy = box_center_xywh_np(prev_box_xywh)

    center_shift = math.sqrt((pred_cx - prev_cx) ** 2 + (pred_cy - prev_cy) ** 2)
    max_center_shift = float(crop_info["crop_size"]) * float(max_center_shift_ratio)

    prev_w = max(float(prev_box_xywh[2]), 1.0)
    prev_h = max(float(prev_box_xywh[3]), 1.0)
    pred_w = max(float(pred_box_xywh[2]), 1.0)
    pred_h = max(float(pred_box_xywh[3]), 1.0)
    scale_change_w = max(pred_w / prev_w, prev_w / pred_w)
    scale_change_h = max(pred_h / prev_h, prev_h / pred_h)
    scale_change = max(scale_change_w, scale_change_h)

    edge_name = edge_sticky(pred_box_xywh, img_w, img_h)

    reject = False
    reason = "accepted"

    if pred_score < score_threshold:
        reject = True
        reason = "low_score"
    elif center_shift > max_center_shift:
        reject = True
        reason = "large_motion"
    elif reject_edge_sticky and edge_name != "" and pred_score < reject_edge_score_threshold:
        reject = True
        reason = f"edge_sticky_{edge_name}"

    debug = {
        "center_shift": float(center_shift),
        "max_center_shift": float(max_center_shift),
        "scale_change": float(scale_change),
        "edge_name": edge_name,
        "accepted": bool(not reject),
        "reason": reason,
    }
    return reject, debug


def postprocess_prediction(
    raw_pred_box_xywh: np.ndarray,
    prev_box_xywh: np.ndarray,
    img_size: Tuple[int, int],
    smooth_alpha: float,
    size_clamp_min_scale: float,
    size_clamp_max_scale: float,
) -> np.ndarray:
    img_w, img_h = img_size

    pred_box = sanitize_box_xywh(raw_pred_box_xywh, img_w, img_h)
    prev_box = sanitize_box_xywh(prev_box_xywh, img_w, img_h)

    # scale 변화는 reject하지 않고 clamp
    pred_box = clamp_box_size_relative(
        box_xywh=pred_box,
        ref_box_xywh=prev_box,
        min_scale=size_clamp_min_scale,
        max_scale=size_clamp_max_scale,
        img_w=img_w,
        img_h=img_h,
    )

    # smoothing
    pred_box = blend_boxes_xywh(prev_box, pred_box, alpha=smooth_alpha)
    pred_box = sanitize_box_xywh(pred_box, img_w, img_h)

    return pred_box.astype(np.float32)


# =========================================================
# Visualization
# =========================================================
def draw_frame_result(
    image: Image.Image,
    pred_box_xywh: np.ndarray,
    gt_box_xywh: Optional[np.ndarray],
    frame_id: int,
    score: float,
    save_path: str,
    accepted: bool = True,
    reason: str = "accepted",
) -> None:
    image = ensure_pil_rgb(image)
    draw = ImageDraw.Draw(image)

    pred_xyxy = xywh_to_xyxy_np(pred_box_xywh)
    pred_color = (255, 0, 0) if accepted else (255, 165, 0)
    draw.rectangle([float(v) for v in pred_xyxy.tolist()], outline=pred_color, width=3)

    if gt_box_xywh is not None:
        gt_xyxy = xywh_to_xyxy_np(gt_box_xywh)
        draw.rectangle([float(v) for v in gt_xyxy.tolist()], outline=(0, 255, 0), width=3)

        pred_t = torch.tensor(pred_box_xywh, dtype=torch.float32).unsqueeze(0)
        gt_t = torch.tensor(gt_box_xywh, dtype=torch.float32).unsqueeze(0)
        iou = matched_box_iou(
            box_xywh_to_xyxy(pred_t),
            box_xywh_to_xyxy(gt_t),
        )[0].item()
        text = f"Frame {frame_id:04d} | Score={score:.3f} | IoU={iou:.3f} | {reason}"
    else:
        text = f"Frame {frame_id:04d} | Score={score:.3f} | {reason}"

    draw.text((5, 5), text, fill=(255, 255, 0))
    image.save(save_path)


# =========================================================
# Tracker state
# =========================================================
class InferenceTracker:
    def __init__(self, model, cfg, device: torch.device) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device

        self.template_memory: List[torch.Tensor] = []
        self.latest_template_pil: Optional[Image.Image] = None
        self.h_prev_list = None
        self.current_box_xywh: Optional[np.ndarray] = None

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


# =========================================================
# Inference
# =========================================================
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
        raise RuntimeError("groundtruth.txt is required for initializing first template.")

    eval_tf = build_eval_transforms(cfg)

    ckpt = torch.load(checkpoint_path, map_location=device)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        loaded_epoch = ckpt.get("epoch", None)
    else:
        model.load_state_dict(ckpt, strict=True)
        loaded_epoch = None

    model.eval()
    tracker = InferenceTracker(model=model, cfg=cfg, device=device)

    # -----------------------------------------------------
    # Test-time hyperparameters
    # -----------------------------------------------------
    score_threshold = float(cfg_get(cfg, "test.accept_score_threshold", 0.50))
    template_update_score_threshold = float(cfg_get(cfg, "test.template_update_score_threshold", 0.70))
    reject_edge_sticky = bool(cfg_get(cfg, "test.reject_edge_sticky", True))
    reject_edge_score_threshold = float(cfg_get(cfg, "test.reject_edge_score_threshold", 0.75))
    max_center_shift_ratio = float(cfg_get(cfg, "test.max_center_shift_ratio", 0.30))

    # IMPORTANT: scale는 reject 기준이 아니라 clamp 기준
    max_scale_change = float(cfg_get(cfg, "test.max_scale_change", 2.20))

    smooth_alpha = float(cfg_get(cfg, "test.smooth_alpha", 0.25))
    size_clamp_min_scale = float(cfg_get(cfg, "test.size_clamp_min_scale", 0.70))
    size_clamp_max_scale = float(cfg_get(cfg, "test.size_clamp_max_scale", 1.60))
    template_update_interval = int(cfg_get(cfg, "test.template_update_interval", 20))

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

    pred_boxes_all: List[np.ndarray] = [tracker.current_box_xywh.copy()]
    pred_scores_all: List[float] = [1.0]
    vis_paths: List[str] = []
    debug_records: List[Dict[str, Any]] = [
        {
            "frame_id": 1,
            "score": 1.0,
            "accepted": True,
            "reason": "init_gt",
            "pred_box_xywh": tracker.current_box_xywh.tolist(),
        }
    ]

    first_vis_path = os.path.join(frame_vis_dir, "00000001.jpg")
    draw_frame_result(
        image=first_img.copy(),
        pred_box_xywh=tracker.current_box_xywh,
        gt_box_xywh=gt_boxes[0],
        frame_id=1,
        score=1.0,
        save_path=first_vis_path,
        accepted=True,
        reason="init_gt",
    )
    vis_paths.append(first_vis_path)

    for idx in range(1, len(image_paths)):
        img = open_image_rgb(image_paths[idx])
        img_w, img_h = img.size

        prev_box_xywh = tracker.current_box_xywh.copy()
        prev_h_prev_list = tracker.h_prev_list

        search_crop, crop_info = sample_target(
            img,
            prev_box_xywh,
            search_area_factor=cfg.data.search_factor,
            output_size=cfg.model.search_size,
        )
        search_crop = ensure_pil_rgb(search_crop)

        if tracker.latest_template_pil is None:
            raise RuntimeError("latest_template_pil is None")

        _, search_t = eval_tf(tracker.latest_template_pil, search_crop)

        template_tensor = tracker.make_template_tensor().to(device)
        search_t = search_t.unsqueeze(0).to(device)

        outputs = model(
            template=template_tensor,
            search=search_t,
            h_prev_list=tracker.h_prev_list,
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

        reject, rej_debug = should_reject_prediction(
            pred_box_xywh=raw_pred_box_xywh,
            prev_box_xywh=prev_box_xywh,
            pred_score=pred_score,
            crop_info=crop_info,
            img_size=(img_w, img_h),
            score_threshold=score_threshold,
            max_center_shift_ratio=max_center_shift_ratio,
            reject_edge_sticky=reject_edge_sticky,
            reject_edge_score_threshold=reject_edge_score_threshold,
        )

        # scale change는 debug에만 남기고 reject는 하지 않음
        motion_scale = compute_motion_and_scale(
            pred_box_xywh=raw_pred_box_xywh,
            prev_box_xywh=prev_box_xywh,
            crop_info=crop_info,
        )
        scale_change = motion_scale["scale_change"]

        if reject:
            final_box_xywh = prev_box_xywh.copy()
            tracker.h_prev_list = prev_h_prev_list
            accepted = False
            reason = rej_debug["reason"]
        else:
            final_box_xywh = postprocess_prediction(
                raw_pred_box_xywh=raw_pred_box_xywh,
                prev_box_xywh=prev_box_xywh,
                img_size=(img_w, img_h),
                smooth_alpha=smooth_alpha,
                size_clamp_min_scale=size_clamp_min_scale,
                size_clamp_max_scale=size_clamp_max_scale,
            )
            tracker.h_prev_list = outputs["h_next_list"]
            accepted = True
            reason = "accepted"
            if scale_change > max_scale_change:
                reason = "accepted_with_scale_clamp"

        tracker.current_box_xywh = sanitize_box_xywh(final_box_xywh, img_w, img_h)

        pred_boxes_all.append(tracker.current_box_xywh.copy())
        pred_scores_all.append(pred_score)

        if (
            accepted
            and pred_score >= template_update_score_threshold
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

        gt_box = gt_boxes[idx] if (gt_boxes is not None and idx < len(gt_boxes)) else None

        vis_path = os.path.join(frame_vis_dir, f"{idx + 1:08d}.jpg")
        draw_frame_result(
            image=img.copy(),
            pred_box_xywh=tracker.current_box_xywh,
            gt_box_xywh=gt_box,
            frame_id=idx + 1,
            score=pred_score,
            save_path=vis_path,
            accepted=accepted,
            reason=reason,
        )
        vis_paths.append(vis_path)

        debug_record = {
            "frame_id": idx + 1,
            "score": float(pred_score),
            "accepted": bool(accepted),
            "reason": reason,
            "raw_pred_box_xywh": raw_pred_box_xywh.tolist(),
            "final_box_xywh": tracker.current_box_xywh.tolist(),
            "prev_box_xywh": prev_box_xywh.tolist(),
            "center_shift": float(motion_scale["center_shift"]),
            "max_center_shift": float(rej_debug["max_center_shift"]),
            "scale_change": float(scale_change),
            "edge_name": rej_debug["edge_name"],
            "crop_info": crop_info,
        }
        debug_records.append(debug_record)

        print(
            f"[Infer] Frame {idx+1:04d}/{len(image_paths):04d} | "
            f"Score {pred_score:.4f} | "
            f"Accepted {accepted} | "
            f"Reason {reason} | "
            f"ScaleChange {scale_change:.4f} | "
            f"FinalBox {tracker.current_box_xywh.tolist()}"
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
        "score_threshold": score_threshold,
        "template_update_score_threshold": template_update_score_threshold,
        "reject_edge_sticky": reject_edge_sticky,
        "reject_edge_score_threshold": reject_edge_score_threshold,
        "max_center_shift_ratio": max_center_shift_ratio,
        "max_scale_change": max_scale_change,
        "smooth_alpha": smooth_alpha,
        "size_clamp_min_scale": size_clamp_min_scale,
        "size_clamp_max_scale": size_clamp_max_scale,
        "template_update_interval": template_update_interval,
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


# =========================================================
# Args / Main
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="checkpoint path, default=best.pth",
    )
    parser.add_argument(
        "--sequence_dir",
        type=str,
        required=True,
        help="path to one GOT-10K style sequence directory",
    )
    parser.add_argument(
        "--output_subdir",
        type=str,
        default="infer",
        help="subdir under experiment dir",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="saved video fps",
    )
    parser.add_argument(
        "--no_video",
        action="store_true",
        help="disable mp4 saving",
    )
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

"""
Example:
python e:/SMTrack_v2/tools/infer.py --sequence_dir E:/SMTrack_v2/data/GOT10K/test/GOT-10k_Test_000002
python e:/SMTrack_v2/tools/infer.py --sequence_dir E:/SMTrack_v2/data/GOT10K/train/GOT-10k_Train_000002
"""