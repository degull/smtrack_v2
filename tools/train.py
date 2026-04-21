from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import warnings
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from PIL.Image import DecompressionBombWarning
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from configs.default import get_config
from datasets.tracking_dataset import (
    GOT10KTrackingDataset,
    build_default_bbox_pair_transform,
    clip_box_xywh,
)
from losses.tracking_loss import build_tracking_loss_from_config
from models.smtrack_sair import build_smtrack_sair_from_config
from tools.tracking_step import (
    ensure_pil_rgb,
    preprocess_crop_to_model_tensor,
    sample_target,
    tracking_step,
    get_tracking_policy_params,
    xywh_to_xyxy_np,
)
from utils.bbox_ops import (
    box_cxcywh_to_xyxy,
    box_xywh_to_xyxy,
    matched_box_iou,
)
from utils.misc import (
    AverageMeter,
    compute_eta,
    ensure_dir,
    format_time,
    get_device,
    set_seed,
)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# =========================================================
# Args / basic utils
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default="", help="checkpoint path to resume from")
    parser.add_argument("--no_resume", action="store_true", help="disable automatic resume")
    return parser.parse_args()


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
    gt_xyxy = (box_cxcywh_to_xyxy(gt_box_norm.unsqueeze(0)).squeeze(0) * size).detach().cpu()
    pred_xyxy = (box_cxcywh_to_xyxy(pred_box_norm.unsqueeze(0)).squeeze(0) * size).detach().cpu()

    draw.rectangle([float(v) for v in gt_xyxy.tolist()], outline=(0, 255, 0), width=3)
    draw.rectangle([float(v) for v in pred_xyxy.tolist()], outline=(255, 0, 0), width=3)

    if title_text:
        draw.text((5, 5), title_text, fill=(255, 255, 0))
    img_pil.save(save_path)


def safe_open_rgb_image(path: str) -> Image.Image:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DecompressionBombWarning)
        img = Image.open(path)
        img.load()
    return ensure_pil_rgb(img.convert("RGB"))


def list_image_files(seq_dir: str) -> List[str]:
    files = []
    for name in sorted(os.listdir(seq_dir)):
        if name.lower().endswith(IMG_EXTS):
            files.append(os.path.join(seq_dir, name))
    return files


def list_sequence_dirs(split_dir: str) -> List[str]:
    return sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])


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


# =========================================================
# Metrics / quality targets
# =========================================================

def compute_batch_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
    target_xyxy = box_cxcywh_to_xyxy(target_boxes)
    return matched_box_iou(pred_xyxy, target_xyxy).clamp(0.0, 1.0)


def compute_iou_xywh_np(box1: np.ndarray, box2: np.ndarray) -> float:
    b1 = torch.tensor(box1, dtype=torch.float32).unsqueeze(0)
    b2 = torch.tensor(box2, dtype=torch.float32).unsqueeze(0)
    iou = matched_box_iou(box_xywh_to_xyxy(b1), box_xywh_to_xyxy(b2))[0].item()
    return float(iou)


def build_quality_targets_advanced(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
    raw_pred_box_xywh: np.ndarray,
    gt_box_xywh: np.ndarray,
    center_shift: float,
    allowed_shift: float,
    scale_change: float,
    max_scale_change: float,
    edge_name: str,
) -> Tuple[torch.Tensor, float, float]:
    with torch.no_grad():
        iou_crop = compute_batch_iou(pred_boxes.detach(), target_boxes.detach())
        valid = valid_mask.float().view(-1)

        raw_iou_image = compute_iou_xywh_np(raw_pred_box_xywh, gt_box_xywh)

        penalty = 1.0
        if raw_iou_image < 0.10:
            penalty *= 0.00
        elif raw_iou_image < 0.20:
            penalty *= 0.05
        elif raw_iou_image < 0.30:
            penalty *= 0.15
        elif raw_iou_image < 0.40:
            penalty *= 0.30
        elif raw_iou_image < 0.55:
            penalty *= 0.55
        elif raw_iou_image < 0.70:
            penalty *= 0.80

        shift_ratio = center_shift / max(allowed_shift, 1e-6)
        if shift_ratio > 1.00:
            penalty *= 0.05
        elif shift_ratio > 0.90:
            penalty *= 0.15
        elif shift_ratio > 0.80:
            penalty *= 0.35
        elif shift_ratio > 0.65:
            penalty *= 0.65

        scale_ratio = scale_change / max(max_scale_change, 1e-6)
        if scale_ratio > 1.00:
            penalty *= 0.05
        elif scale_ratio > 0.90:
            penalty *= 0.15
        elif scale_ratio > 0.80:
            penalty *= 0.35
        elif scale_ratio > 0.65:
            penalty *= 0.70

        if edge_name != "":
            penalty *= 0.35

        if raw_iou_image < 0.20 and shift_ratio > 0.90:
            penalty *= 0.10
        if raw_iou_image < 0.20 and scale_ratio > 0.90:
            penalty *= 0.10

        penalty = float(np.clip(penalty, 0.0, 1.0))
        quality = (iou_crop * valid * penalty).unsqueeze(-1).clamp(0.0, 1.0)
        return quality, float(raw_iou_image), float(penalty)


def integrate_pair_target_score(
    base_target_scores: torch.Tensor,
    pair_target_score: torch.Tensor,
    valid_mask: torch.Tensor,
    blend_weight: float = 0.40,
    floor_scale: float = 0.40,
) -> torch.Tensor:
    with torch.no_grad():
        valid = valid_mask.float().view(-1, 1)
        pair_score = pair_target_score.float().view(1, 1).clamp(0.0, 1.0)

        pair_floor = (floor_scale * pair_score) * valid
        mixed = (1.0 - blend_weight) * base_target_scores + blend_weight * pair_score * valid
        out = torch.maximum(mixed, pair_floor)
        out = out * valid
        return out.clamp(0.0, 1.0)


def build_recovery_quality_targets(
    recovery_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
    base_target_scores: torch.Tensor,
    reject_like: bool,
    suspicious_like: bool,
) -> torch.Tensor:
    with torch.no_grad():
        iou_recovery = compute_batch_iou(recovery_boxes.detach(), target_boxes.detach())
        valid = valid_mask.float().view(-1)

        target = (iou_recovery * valid).unsqueeze(-1)

        if reject_like:
            boosted = torch.maximum(target, base_target_scores * 1.15)
        elif suspicious_like:
            boosted = torch.maximum(target, base_target_scores * 1.08)
        else:
            boosted = torch.maximum(target, base_target_scores)

        low_mask_1 = (iou_recovery < 0.10).unsqueeze(-1)
        low_mask_2 = ((iou_recovery >= 0.10) & (iou_recovery < 0.20)).unsqueeze(-1)
        low_mask_3 = ((iou_recovery >= 0.20) & (iou_recovery < 0.35)).unsqueeze(-1)

        boosted = torch.where(low_mask_1, boosted * 0.05, boosted)
        boosted = torch.where(low_mask_2, boosted * 0.20, boosted)
        boosted = torch.where(low_mask_3, boosted * 0.50, boosted)

        boosted = boosted * valid.unsqueeze(-1)
        return boosted.clamp(0.0, 1.0)


# =========================================================
# Teacher forcing / template update
# =========================================================

def get_teacher_force_prob_for_epoch(cfg, epoch: int) -> float:
    if not bool(getattr(cfg.train, "use_teacher_force_schedule", True)):
        return float(getattr(cfg.train, "teacher_force_prob", 0.20))

    p1 = float(getattr(cfg.train, "teacher_force_prob_start", 0.25))
    p2 = float(getattr(cfg.train, "teacher_force_prob_mid", 0.10))
    p3 = float(getattr(cfg.train, "teacher_force_prob_end", 0.02))

    e1 = int(getattr(cfg.train, "teacher_force_mid_epoch", 10))
    e2 = int(getattr(cfg.train, "teacher_force_end_epoch", 25))

    if epoch <= e1:
        return p1
    if epoch <= e2:
        return p2
    return p3


def should_update_template_train(
    cfg,
    epoch: int,
    step_result,
    pred_score: float,
    reject_streak: int,
    accept_streak: int,
    step_index: int,
) -> bool:
    warmup_epoch = int(getattr(cfg.train, "template_update_warmup_epoch", 3))
    min_accept_streak = int(getattr(cfg.train, "train_template_update_min_accept_streak", 2))
    score_thr = float(getattr(cfg.train, "train_template_update_score_threshold", 0.25))
    interval = int(getattr(cfg.train, "train_template_update_interval", getattr(cfg.test, "template_update_interval", 5)))

    if epoch < warmup_epoch:
        return False
    if interval <= 0 or ((step_index + 1) % interval) != 0:
        return False
    if reject_streak != 0:
        return False
    if accept_streak < min_accept_streak:
        return False
    if getattr(step_result, "hard_reject", False) or getattr(step_result, "suspicious", False):
        return False
    if pred_score < score_thr:
        return False
    return True


# =========================================================
# Template memory / path helpers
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


def split_paths(path_blob: Any) -> List[str]:
    if isinstance(path_blob, str):
        return [x for x in path_blob.split("\n") if x.strip() != ""]
    if isinstance(path_blob, (list, tuple)):
        return [str(x) for x in path_blob]
    raise TypeError(f"Unsupported path blob type: {type(path_blob)}")


# =========================================================
# Crop safety
# =========================================================

def build_target_box_norm_in_crop(gt_box_xywh: np.ndarray, crop_info: Dict[str, float]) -> np.ndarray:
    crop_x1 = crop_info["crop_x1"]
    crop_y1 = crop_info["crop_y1"]
    crop_size = max(float(crop_info["crop_size"]), 1e-6)

    x, y, w, h = gt_box_xywh.astype(np.float32)
    cx = x + 0.5 * w
    cy = y + 0.5 * h

    return np.clip(
        np.array(
            [(cx - crop_x1) / crop_size, (cy - crop_y1) / crop_size, w / crop_size, h / crop_size],
            dtype=np.float32,
        ),
        0.0,
        1.0,
    )


def sanitize_box_for_train_crop(
    current_box_xywh: np.ndarray,
    gt_box_xywh: np.ndarray,
    img_w: int,
    img_h: int,
    cfg,
) -> np.ndarray:
    min_box = float(getattr(cfg.data, "min_box_size", 2.0))
    max_box_ratio = float(getattr(cfg.train, "train_crop_max_box_ratio", 0.60))
    max_area_ratio = float(getattr(cfg.train, "train_crop_max_area_ratio", 0.30))
    max_aspect_ratio = float(getattr(cfg.train, "train_crop_max_aspect_ratio", 6.0))
    center_out_margin_ratio = float(getattr(cfg.train, "train_crop_center_out_margin_ratio", 0.25))

    gt_box = clip_box_xywh(gt_box_xywh.astype(np.float32), img_w, img_h, min_size=min_box)

    box = np.array(current_box_xywh, dtype=np.float32).copy()
    if box.shape[0] != 4 or not np.isfinite(box).all():
        return gt_box

    box = clip_box_xywh(box, img_w, img_h, min_size=min_box)
    x, y, w, h = box.tolist()

    if w <= 0 or h <= 0:
        return gt_box

    if w > img_w * max_box_ratio or h > img_h * max_box_ratio:
        return gt_box

    if (w * h) > (img_w * img_h * max_area_ratio):
        return gt_box

    aspect = max(w / max(h, 1e-6), h / max(w, 1e-6))
    if aspect > max_aspect_ratio:
        return gt_box

    cx = x + 0.5 * w
    cy = y + 0.5 * h
    margin_x = img_w * center_out_margin_ratio
    margin_y = img_h * center_out_margin_ratio
    if cx < -margin_x or cx > img_w + margin_x or cy < -margin_y or cy > img_h + margin_y:
        return gt_box

    return box


def pred_box_norm_to_image_xywh(
    pred_box_norm: np.ndarray,
    crop_info: Dict[str, float],
    img_w: int,
    img_h: int,
    min_box_size: float = 2.0,
) -> np.ndarray:
    cx, cy, w, h = pred_box_norm.astype(np.float32)

    crop_x1 = float(crop_info["crop_x1"])
    crop_y1 = float(crop_info["crop_y1"])
    crop_size = max(float(crop_info["crop_size"]), 1e-6)

    pred_cx = crop_x1 + cx * crop_size
    pred_cy = crop_y1 + cy * crop_size
    pred_w = w * crop_size
    pred_h = h * crop_size

    box = np.array(
        [pred_cx - 0.5 * pred_w, pred_cy - 0.5 * pred_h, pred_w, pred_h],
        dtype=np.float32,
    )
    return clip_box_xywh(box, img_w, img_h, min_size=min_box_size)


def crop_search_and_target_for_train(
    img: Image.Image,
    crop_box_xywh: np.ndarray,
    gt_box_xywh: np.ndarray,
    cfg,
    device: torch.device,
):
    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)

    search_factor = float(getattr(cfg.test, "search_factor", cfg.data.search_factor))

    search_crop, _, crop_info = sample_target(
        img,
        crop_box_xywh,
        search_area_factor=search_factor,
        output_size=cfg.model.search_size,
    )

    search_tensor = preprocess_crop_to_model_tensor(
        search_crop,
        mean,
        std,
        device=device,
    )

    target_box_norm_np = build_target_box_norm_in_crop(gt_box_xywh, crop_info)
    target_boxes_t = torch.from_numpy(target_box_norm_np).unsqueeze(0).to(device=device, dtype=torch.float32)

    return search_tensor, target_boxes_t, crop_info


# =========================================================
# Module probe
# =========================================================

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


def score_inside_outside_from_box_norm(
    score_map_2d: np.ndarray,
    gt_box_norm: np.ndarray,
) -> Tuple[float, float]:
    h, w = score_map_2d.shape
    cx, cy, bw, bh = gt_box_norm.astype(np.float32)

    x1 = (cx - 0.5 * bw) * w
    y1 = (cy - 0.5 * bh) * h
    x2 = (cx + 0.5 * bw) * w
    y2 = (cy + 0.5 * bh) * h

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    inside = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
    outside = ~inside

    inside_score = float(score_map_2d[inside].mean()) if inside.any() else 0.0
    outside_score = float(score_map_2d[outside].mean()) if outside.any() else 0.0
    return inside_score, outside_score


@torch.no_grad()
def save_module_probe_visualization(
    model,
    cfg,
    device: torch.device,
    template_input: torch.Tensor,
    search_tensor: torch.Tensor,
    gt_box_norm: torch.Tensor,
    save_dir: str,
    prefix: str,
) -> None:
    ensure_dir(save_dir)

    template_input = template_input.to(device)
    search_input = search_tensor.unsqueeze(0).to(device)
    gt_box_norm = gt_box_norm.to(device)

    was_training = model.training
    model.eval()

    outputs = model(
        template=template_input,
        search=search_input,
        h_prev_list=None,
        return_aux=True,
    )

    if was_training:
        model.train()

    search_grid = outputs.get("search_grid", None)
    if search_grid is None:
        return

    gh, gw = search_grid
    out_size = search_tensor.shape[-1]

    tgsn_aux = outputs.get("tgsn_aux", {})
    backbone_aux = outputs.get("backbone_aux", {})
    air_aux = outputs.get("air_aux", {})

    x_tokens = outputs.get("search_tokens", None)
    tgsn_out = outputs.get("tgsn_out", None)
    backbone_out = outputs.get("backbone_out", None)
    air_out = outputs.get("air_out", None)
    z_tokens = outputs.get("template_tokens", None)

    if x_tokens is None or tgsn_out is None or backbone_out is None or air_out is None or z_tokens is None:
        return

    template_proto = F.normalize(z_tokens.mean(dim=1), dim=-1)

    def cosine_targetness(tokens: torch.Tensor) -> torch.Tensor:
        x = F.normalize(tokens, dim=-1)
        sim = (x * template_proto.unsqueeze(1)).sum(dim=-1)
        return sim.squeeze(0).view(gh, gw)

    def delta_map(cur: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        d = (cur - prev).norm(dim=-1)
        return d.squeeze(0).view(gh, gw)

    def scalar_token_map(v: torch.Tensor) -> torch.Tensor:
        if v.dim() != 3:
            raise ValueError(f"Expected [B,N,*], got {list(v.shape)}")
        if v.shape[-1] == 1:
            return v.squeeze(0).squeeze(-1).view(gh, gw)
        return v.mean(dim=-1).squeeze(0).view(gh, gw)

    if isinstance(tgsn_aux, dict) and "similarity" in tgsn_aux:
        tgsn_target_map = scalar_token_map(tgsn_aux["similarity"])
    else:
        tgsn_target_map = cosine_targetness(tgsn_out)

    if isinstance(backbone_aux, dict) and "final_target_prior" in backbone_aux and backbone_aux["final_target_prior"] is not None:
        backbone_target_prior_map = scalar_token_map(backbone_aux["final_target_prior"])
    else:
        backbone_target_prior_map = cosine_targetness(backbone_out)

    backbone_output_target_map = cosine_targetness(backbone_out)
    air_target_map = cosine_targetness(air_out)

    tgsn_delta_map = delta_map(tgsn_out, x_tokens)
    backbone_delta_map = delta_map(backbone_out, tgsn_out)
    air_delta_map = delta_map(air_out, backbone_out)

    if isinstance(air_aux, dict) and "recovery_gate" in air_aux:
        air_gate_map = scalar_token_map(air_aux["recovery_gate"])
    else:
        air_gate_map = air_target_map.clone()

    if isinstance(air_aux, dict) and "target_recovery_vector" in air_aux:
        air_recovery_vector_map = scalar_token_map(
            air_aux["target_recovery_vector"].norm(dim=-1, keepdim=True)
        )
    else:
        air_recovery_vector_map = air_delta_map.clone()

    maps = {
        "tgsn_target": normalize_map_tensor(tgsn_target_map),
        "backbone_target_prior": normalize_map_tensor(backbone_target_prior_map),
        "backbone_output_target": normalize_map_tensor(backbone_output_target_map),
        "air_target": normalize_map_tensor(air_target_map),
        "tgsn_delta": normalize_map_tensor(tgsn_delta_map),
        "backbone_delta": normalize_map_tensor(backbone_delta_map),
        "air_delta": normalize_map_tensor(air_delta_map),
        "air_gate": normalize_map_tensor(air_gate_map),
        "air_recovery_vector": normalize_map_tensor(air_recovery_vector_map),
    }

    metrics = {}
    gt_box_np = gt_box_norm.detach().cpu().numpy()

    for name, tmap in maps.items():
        overlay = tensor_hw_to_overlay(search_tensor, tmap, cfg.data.mean, cfg.data.std, out_size)
        save_overlay_with_box(
            overlay,
            gt_box_norm.detach().cpu(),
            os.path.join(save_dir, f"{prefix}_{name}_overlay.png"),
            f"{name} + GT",
        )

        plt.figure(figsize=(5, 5))
        plt.imshow(tmap.detach().cpu().numpy(), cmap="jet")
        plt.colorbar()
        plt.title(name)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}_{name}_map_16x16.png"))
        plt.close()

        inside, outside = score_inside_outside_from_box_norm(
            tmap.detach().cpu().numpy(),
            gt_box_np,
        )
        metrics[f"{name}_inside"] = inside
        metrics[f"{name}_outside"] = outside
        metrics[f"{name}_gap"] = inside - outside

    with open(os.path.join(save_dir, f"{prefix}_module_probe_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


# =========================================================
# Train / val rollout
# =========================================================

def parse_temporal_batch(batch: Dict[str, Any]):
    return (
        batch["template"],
        batch["init_box_xywh"].float(),
        batch["search_gt_bbox_xywh_seq"].float(),
        batch["valid_seq"].float(),
        batch["search_image_paths_str"],
        batch["target_score"].float(),
    )


def run_one_sequence_rollout(
    model,
    criterion,
    template: torch.Tensor,
    init_box_xywh: torch.Tensor,
    search_image_paths: List[str],
    gt_box_seq: torch.Tensor,
    valid_seq: torch.Tensor,
    pair_target_score: torch.Tensor,
    cfg,
    device: torch.device,
    epoch: int,
    is_train: bool,
):
    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)
    teacher_force_prob = get_teacher_force_prob_for_epoch(cfg, epoch)
    max_templates = int(cfg.data.num_templates)

    template_memory = template_tensor_to_memory_list(template.detach().cpu())
    current_box_xywh = init_box_xywh.detach().cpu().numpy().astype(np.float32)
    last_good_box_xywh = current_box_xywh.copy()
    h_prev_list = None

    pair_target_score = pair_target_score.to(device).float().view(1)

    step_losses = []
    step_cls, step_l1, step_giou = [], [], []
    step_recovery_cls, step_recovery_iou = [], []
    step_backbone_cls, step_backbone_score = [], []
    step_ious, step_scores, step_score_targets = [], [], []
    step_alphas, step_final_confs = [], []

    final_outputs = None
    final_target_boxes = None
    final_search_tensor_for_vis = None
    final_template_input_for_probe = None

    reject_streak = 0
    accept_streak = 0

    score_floor = float(getattr(cfg.train, "clamp_target_scores_min", 0.25))
    recovery_score_floor = float(getattr(cfg.train, "clamp_recovery_target_scores_min", 0.25))
    backbone_score_floor = float(getattr(cfg.train, "clamp_backbone_target_scores_min", score_floor))
    min_box = float(getattr(cfg.data, "min_box_size", 2.0))
    gt_crop_warmup_epoch = int(getattr(cfg.train, "train_gt_crop_warmup_epoch", 2))

    for t, img_path in enumerate(search_image_paths):
        img = safe_open_rgb_image(img_path)
        img_w, img_h = img.size
        gt_box_xywh = gt_box_seq[t].detach().cpu().numpy().astype(np.float32)
        gt_box_xywh = clip_box_xywh(gt_box_xywh, img_w, img_h, min_size=min_box)

        template_input_t = template_memory_to_input(template_memory).to(device)
        valid_mask_t = valid_seq[t].view(1, -1).to(device)

        if is_train:
            if epoch <= gt_crop_warmup_epoch:
                crop_box_xywh = gt_box_xywh.copy()
            else:
                crop_box_xywh = sanitize_box_for_train_crop(
                    current_box_xywh=current_box_xywh,
                    gt_box_xywh=gt_box_xywh,
                    img_w=img_w,
                    img_h=img_h,
                    cfg=cfg,
                )

            search_tensor_t, target_boxes_t, crop_info = crop_search_and_target_for_train(
                img=img,
                crop_box_xywh=crop_box_xywh,
                gt_box_xywh=gt_box_xywh,
                cfg=cfg,
                device=device,
            )

            outputs = model(
                template=template_input_t,
                search=search_tensor_t,
                h_prev_list=h_prev_list,
                return_aux=False,
            )

            pred_boxes_t = outputs["pred_boxes"]
            pred_scores_t = outputs["pred_scores"]
            recovery_boxes_t = outputs.get("recovery_boxes", None)
            recovery_scores_t = outputs.get("recovery_scores", None)
            backbone_scores_t = outputs.get("backbone_scores", None)

            pred_box_norm_np = pred_boxes_t[0].detach().cpu().numpy().astype(np.float32)
            raw_pred_box_xywh = pred_box_norm_to_image_xywh(
                pred_box_norm=pred_box_norm_np,
                crop_info=crop_info,
                img_w=img_w,
                img_h=img_h,
                min_box_size=min_box,
            )
            pred_score = float(pred_scores_t[0].detach().sigmoid().item())

            step_result = SimpleNamespace(
                raw_pred_box_xywh=raw_pred_box_xywh.copy(),
                center_shift=0.0,
                allowed_shift=1.0,
                scale_change=1.0,
                max_scale_change_used=1.0,
                edge_name="",
                hard_reject=False,
                suspicious=False,
                final_box_xywh=raw_pred_box_xywh.copy(),
                search_tensor=search_tensor_t[0].detach().cpu(),
                h_prev_list_next=outputs.get("h_next_list", h_prev_list),
                reject_streak_next=0,
                accept_streak_next=accept_streak + 1,
                update_alpha=1.0,
                final_confidence=pred_score,
                crop_info=crop_info,
            )
        else:
            step_result = tracking_step(
                model=model,
                template_input_t=template_input_t,
                image=img,
                current_box_xywh=current_box_xywh,
                h_prev_list=h_prev_list,
                cfg=cfg,
                device=device,
                reject_streak=reject_streak,
                accept_streak=accept_streak,
                last_good_box_xywh=last_good_box_xywh,
            )

            outputs = step_result.outputs
            pred_boxes_t = outputs["pred_boxes"]
            pred_scores_t = outputs["pred_scores"]
            recovery_boxes_t = outputs.get("recovery_boxes", None)
            recovery_scores_t = outputs.get("recovery_scores", None)
            backbone_scores_t = outputs.get("backbone_scores", None)
            pred_score = float(step_result.pred_score)

            target_box_norm_np = build_target_box_norm_in_crop(gt_box_xywh, step_result.crop_info)
            target_boxes_t = torch.from_numpy(target_box_norm_np).unsqueeze(0).to(device=device, dtype=torch.float32)

        base_target_scores_t, _, _ = build_quality_targets_advanced(
            pred_boxes=pred_boxes_t,
            target_boxes=target_boxes_t,
            valid_mask=valid_mask_t,
            raw_pred_box_xywh=step_result.raw_pred_box_xywh,
            gt_box_xywh=gt_box_xywh,
            center_shift=step_result.center_shift,
            allowed_shift=step_result.allowed_shift,
            scale_change=step_result.scale_change,
            max_scale_change=step_result.max_scale_change_used,
            edge_name=step_result.edge_name,
        )

        target_scores_t = integrate_pair_target_score(
            base_target_scores=base_target_scores_t,
            pair_target_score=pair_target_score,
            valid_mask=valid_mask_t,
            blend_weight=float(getattr(cfg.train, "target_score_blend_weight", 0.40)),
            floor_scale=float(getattr(cfg.train, "target_score_floor_scale", 0.40)),
        )
        target_scores_t = torch.clamp(target_scores_t, min=score_floor, max=1.0)

        backbone_target_scores_t = torch.clamp(target_scores_t.clone(), min=backbone_score_floor, max=1.0)

        recovery_target_scores_t = None
        if recovery_boxes_t is not None and recovery_scores_t is not None:
            recovery_target_scores_t = build_recovery_quality_targets(
                recovery_boxes=recovery_boxes_t,
                target_boxes=target_boxes_t,
                valid_mask=valid_mask_t,
                base_target_scores=target_scores_t,
                reject_like=bool(step_result.hard_reject),
                suspicious_like=bool(step_result.suspicious),
            )
            recovery_target_scores_t = torch.clamp(recovery_target_scores_t, min=recovery_score_floor, max=1.0)

        raw_loss_t, loss_dict_t = criterion(
            pred_boxes=pred_boxes_t,
            pred_scores=pred_scores_t,
            target_boxes=target_boxes_t,
            target_scores=target_scores_t,
            recovery_boxes=recovery_boxes_t,
            recovery_scores=recovery_scores_t,
            recovery_target_boxes=target_boxes_t,
            recovery_target_scores=recovery_target_scores_t,
            backbone_scores=backbone_scores_t,
            backbone_target_scores=backbone_target_scores_t,
            return_aux=True,
        )

        if not torch.isfinite(raw_loss_t):
            return None, None, None, None, {"skip_batch": True, "skip_reason": "nonfinite_loss"}, None, None

        step_losses.append(raw_loss_t)
        step_cls.append(loss_dict_t["loss_cls"])
        step_l1.append(loss_dict_t["loss_l1"])
        step_giou.append(loss_dict_t["loss_giou"])
        step_recovery_cls.append(loss_dict_t.get("recovery_loss_cls", pred_boxes_t.new_zeros(())))
        step_recovery_iou.append(loss_dict_t.get("recovery_box_iou_mean", pred_boxes_t.new_zeros(())))
        step_backbone_cls.append(loss_dict_t.get("backbone_loss_cls", pred_boxes_t.new_zeros(())))
        step_backbone_score.append(loss_dict_t.get("backbone_loss_score", pred_boxes_t.new_zeros(())))

        with torch.no_grad():
            step_ious.append(compute_batch_iou(pred_boxes_t.detach(), target_boxes_t.detach()).mean())
            step_scores.append(pred_scores_t.detach().sigmoid().mean())
            step_score_targets.append(target_scores_t.detach().mean())
            step_alphas.append(torch.tensor(float(getattr(step_result, "update_alpha", 1.0)), device=device))
            step_final_confs.append(torch.tensor(float(getattr(step_result, "final_confidence", pred_score)), device=device))

        current_box_xywh = clip_box_xywh(
            step_result.final_box_xywh.copy(),
            img_w,
            img_h,
            min_size=min_box,
        )
        if not getattr(step_result, "hard_reject", False) and not getattr(step_result, "suspicious", False):
            last_good_box_xywh = current_box_xywh.copy()

        h_prev_list = getattr(step_result, "h_prev_list_next", outputs.get("h_next_list", h_prev_list))
        reject_streak = int(getattr(step_result, "reject_streak_next", 0))
        accept_streak = int(getattr(step_result, "accept_streak_next", accept_streak + 1))

        if should_update_template_train(
            cfg=cfg,
            epoch=epoch,
            step_result=step_result,
            pred_score=pred_score,
            reject_streak=reject_streak,
            accept_streak=accept_streak,
            step_index=t,
        ):
            use_teacher_force_box = is_train and (random.random() < teacher_force_prob)
            template_box_xywh = gt_box_xywh.copy() if use_teacher_force_box else last_good_box_xywh.copy()
            template_box_xywh = clip_box_xywh(template_box_xywh, img_w, img_h, min_size=min_box)

            new_template_crop, _, _ = sample_target(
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
                keep_initial_template=bool(getattr(cfg.train, "keep_initial_template", True)),
            )

        final_outputs = outputs
        final_target_boxes = target_boxes_t
        final_search_tensor_for_vis = step_result.search_tensor
        final_template_input_for_probe = template_input_t.detach().cpu()

    total_loss = torch.stack(step_losses).mean()
    agg_loss_dict = {
        "loss_cls": torch.stack(step_cls).mean(),
        "loss_l1": torch.stack(step_l1).mean(),
        "loss_giou": torch.stack(step_giou).mean(),
        "recovery_loss_cls": torch.stack(step_recovery_cls).mean(),
        "recovery_box_iou_mean": torch.stack(step_recovery_iou).mean(),
        "backbone_loss_cls": torch.stack(step_backbone_cls).mean(),
        "backbone_loss_score": torch.stack(step_backbone_score).mean(),
    }

    stats = {
        "iou": float(torch.stack(step_ious).mean().item()),
        "score": float(torch.stack(step_scores).mean().item()),
        "score_tgt": float(torch.stack(step_score_targets).mean().item()),
        "alpha": float(torch.stack(step_alphas).mean().item()),
        "final_confidence": float(torch.stack(step_final_confs).mean().item()),
        "recovery_cls": float(agg_loss_dict["recovery_loss_cls"].item()),
        "recovery_iou": float(agg_loss_dict["recovery_box_iou_mean"].item()),
        "backbone_cls": float(agg_loss_dict["backbone_loss_cls"].item()),
        "backbone_score": float(agg_loss_dict["backbone_loss_score"].item()),
        "seq_len": len(search_image_paths),
        "teacher_force_prob": float(teacher_force_prob),
        "final_search_tensor_for_vis": final_search_tensor_for_vis,
        "skip_batch": False,
    }
    return total_loss, agg_loss_dict, final_outputs, final_target_boxes, stats, final_search_tensor_for_vis, final_template_input_for_probe


def run_batch_rollout(model, criterion, batch, cfg, device, epoch: int, is_train: bool):
    template_batch, init_box_batch, gt_seq_batch, valid_seq_batch, paths_blob_batch, target_score_batch = parse_temporal_batch(batch)
    batch_size = template_batch.shape[0]

    loss_list, cls_list, l1_list, giou_list = [], [], [], []
    recovery_cls_list, recovery_iou_list = [], []
    backbone_cls_list, backbone_score_list = [], []
    iou_list, score_list, score_tgt_list = [], [], []
    alpha_list, final_conf_list = [], []

    final_outputs_any = None
    final_target_any = None
    final_search_tensor_any = None
    final_template_input_any = None
    skipped = 0

    for b in range(batch_size):
        paths_b = split_paths(paths_blob_batch[b])
        loss_b, loss_dict_b, final_outputs_b, final_target_b, stats_b, final_search_tensor_b, final_template_input_b = run_one_sequence_rollout(
            model=model,
            criterion=criterion,
            template=template_batch[b],
            init_box_xywh=init_box_batch[b],
            search_image_paths=paths_b,
            gt_box_seq=gt_seq_batch[b],
            valid_seq=valid_seq_batch[b],
            pair_target_score=target_score_batch[b],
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
        recovery_cls_list.append(loss_dict_b.get("recovery_loss_cls", torch.tensor(0.0, device=device)))
        recovery_iou_list.append(loss_dict_b.get("recovery_box_iou_mean", torch.tensor(0.0, device=device)))
        backbone_cls_list.append(loss_dict_b.get("backbone_loss_cls", torch.tensor(0.0, device=device)))
        backbone_score_list.append(loss_dict_b.get("backbone_loss_score", torch.tensor(0.0, device=device)))
        iou_list.append(torch.tensor(stats_b["iou"], device=device))
        score_list.append(torch.tensor(stats_b["score"], device=device))
        score_tgt_list.append(torch.tensor(stats_b["score_tgt"], device=device))
        alpha_list.append(torch.tensor(stats_b["alpha"], device=device))
        final_conf_list.append(torch.tensor(stats_b["final_confidence"], device=device))

        final_outputs_any = final_outputs_b
        final_target_any = final_target_b
        final_search_tensor_any = final_search_tensor_b
        final_template_input_any = final_template_input_b

    if len(loss_list) == 0:
        return None, None, None, None, {"skip_batch": True, "skip_reason": "all_samples_skipped"}, None, None

    out_loss = torch.stack(loss_list).mean()
    out_dict = {
        "loss_cls": torch.stack(cls_list).mean(),
        "loss_l1": torch.stack(l1_list).mean(),
        "loss_giou": torch.stack(giou_list).mean(),
        "recovery_loss_cls": torch.stack(recovery_cls_list).mean(),
        "recovery_box_iou_mean": torch.stack(recovery_iou_list).mean(),
        "backbone_loss_cls": torch.stack(backbone_cls_list).mean(),
        "backbone_loss_score": torch.stack(backbone_score_list).mean(),
    }
    stats = {
        "iou": float(torch.stack(iou_list).mean().item()),
        "score": float(torch.stack(score_list).mean().item()),
        "score_tgt": float(torch.stack(score_tgt_list).mean().item()),
        "alpha": float(torch.stack(alpha_list).mean().item()),
        "final_confidence": float(torch.stack(final_conf_list).mean().item()),
        "recovery_cls": float(torch.stack(recovery_cls_list).mean().item()),
        "recovery_iou": float(torch.stack(recovery_iou_list).mean().item()),
        "backbone_cls": float(torch.stack(backbone_cls_list).mean().item()),
        "backbone_score": float(torch.stack(backbone_score_list).mean().item()),
        "skip_batch": False,
        "skipped_samples": skipped,
    }
    return out_loss, out_dict, final_outputs_any, final_target_any, stats, final_search_tensor_any, final_template_input_any


# =========================================================
# Mini infer / online val
# =========================================================

def build_fixed_mini_infer_sequence(cfg, split: str = "val") -> Optional[str]:
    seq_dir_from_cfg = getattr(cfg.train, "mini_infer_sequence_dir", None)
    if seq_dir_from_cfg is not None and str(seq_dir_from_cfg).strip() != "":
        if os.path.isdir(seq_dir_from_cfg):
            return seq_dir_from_cfg

    split_dir = os.path.join(cfg.data.data_root, split)
    if not os.path.isdir(split_dir):
        return None

    seq_names = sorted(os.listdir(split_dir))
    for name in seq_names:
        seq_dir = os.path.join(split_dir, name)
        gt_path = os.path.join(seq_dir, "groundtruth.txt")
        if os.path.isdir(seq_dir) and os.path.isfile(gt_path):
            return seq_dir
    return None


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

    text = (
        f"Frame {frame_id:04d} | ScoreRaw={score_raw:.3f} | FinalConf={final_conf:.3f} | "
        f"alpha={update_alpha:.3f} | {reason}"
    )
    draw.text((5, 5), text, fill=(255, 255, 0))
    image.save(save_path)


@torch.no_grad()
def run_fixed_mini_infer(
    model,
    cfg,
    device: torch.device,
    seq_dir: str,
    save_dir: Optional[str] = None,
    max_frames: Optional[int] = None,
):
    image_paths = list_image_files(seq_dir)
    gt_boxes = load_gt_boxes(os.path.join(seq_dir, "groundtruth.txt"))
    if len(image_paths) == 0 or gt_boxes is None or len(gt_boxes) == 0:
        return None

    if max_frames is not None:
        image_paths = image_paths[:max_frames]
        gt_boxes = gt_boxes[:max_frames]

    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)
    params = get_tracking_policy_params(cfg)
    min_box = float(getattr(cfg.data, "min_box_size", 2.0))

    first_img = safe_open_rgb_image(image_paths[0])
    img_w, img_h = first_img.size
    first_box = clip_box_xywh(gt_boxes[0].copy(), img_w, img_h, min_size=min_box)

    template_crop, _, _ = sample_target(
        first_img,
        first_box,
        search_area_factor=cfg.data.template_factor,
        output_size=cfg.model.template_size,
    )
    template_t = preprocess_crop_to_model_tensor(template_crop, mean, std, device=device)

    max_templates = int(cfg.data.num_templates)
    template_memory = [template_t.clone() for _ in range(max_templates)]

    current_box_xywh = first_box.copy()
    last_good_box_xywh = first_box.copy()
    h_prev_list = None
    reject_streak = 0
    accept_streak = 0

    pred_boxes = [current_box_xywh.copy()]
    frame_scores = [1.0]
    frame_final_confs = [1.0]
    reject_flags = [0]
    reasons = ["init_gt"]

    if save_dir is not None:
        ensure_dir(save_dir)
        draw_frame_result(
            image=first_img.copy(),
            pred_box_xywh=current_box_xywh,
            gt_box_xywh=gt_boxes[0],
            frame_id=1,
            score_raw=1.0,
            final_conf=1.0,
            save_path=os.path.join(save_dir, "00000001.jpg"),
            update_alpha=1.0,
            reason="init_gt",
        )

    for idx in range(1, len(image_paths)):
        img = safe_open_rgb_image(image_paths[idx])

        if len(template_memory) == 1:
            template_input_t = template_memory[0]
        else:
            template_input_t = torch.stack([x.squeeze(0) for x in template_memory], dim=0).unsqueeze(0)

        step_result = tracking_step(
            model=model,
            template_input_t=template_input_t.to(device),
            image=img,
            current_box_xywh=current_box_xywh,
            h_prev_list=h_prev_list,
            cfg=cfg,
            device=device,
            reject_streak=reject_streak,
            accept_streak=accept_streak,
            last_good_box_xywh=last_good_box_xywh,
        )

        current_box_xywh = step_result.final_box_xywh.copy()

        if hasattr(step_result, "last_good_box_xywh_next") and step_result.last_good_box_xywh_next is not None:
            last_good_box_xywh = step_result.last_good_box_xywh_next.copy()
        elif not getattr(step_result, "hard_reject", False) and not getattr(step_result, "suspicious", False):
            last_good_box_xywh = step_result.final_box_xywh.copy()

        h_prev_list = getattr(step_result, "h_prev_list_next", h_prev_list)
        reject_streak = int(getattr(step_result, "reject_streak_next", 0))
        accept_streak = int(getattr(step_result, "accept_streak_next", accept_streak + 1))

        pred_boxes.append(current_box_xywh.copy())
        frame_scores.append(float(getattr(step_result, "pred_score", 0.0)))
        frame_final_confs.append(float(getattr(step_result, "final_confidence", 0.0)))
        reject_flags.append(1 if getattr(step_result, "hard_reject", False) or getattr(step_result, "suspicious", False) else 0)
        reasons.append(str(getattr(step_result, "reason", "na")))

        if (
            float(getattr(step_result, "pred_score", 0.0)) >= params.template_update_score_threshold
            and reject_streak == 0
            and (not getattr(step_result, "suspicious", False))
            and params.template_update_interval > 0
            and (idx % params.template_update_interval) == 0
        ):
            template_box_xywh = last_good_box_xywh.copy() if last_good_box_xywh is not None else current_box_xywh.copy()
            template_box_xywh = clip_box_xywh(template_box_xywh, img.width, img.height, min_size=min_box)

            new_template_crop, _, _ = sample_target(
                img,
                template_box_xywh,
                search_area_factor=cfg.data.template_factor,
                output_size=cfg.model.template_size,
            )
            new_template_t = preprocess_crop_to_model_tensor(new_template_crop, mean, std, device=device)
            template_memory.append(new_template_t)
            if len(template_memory) > max_templates:
                template_memory = template_memory[-max_templates:]

        if save_dir is not None:
            draw_frame_result(
                image=img.copy(),
                pred_box_xywh=current_box_xywh,
                gt_box_xywh=gt_boxes[idx] if idx < len(gt_boxes) else None,
                frame_id=idx + 1,
                score_raw=float(getattr(step_result, "pred_score", 0.0)),
                final_conf=float(getattr(step_result, "final_confidence", 0.0)),
                save_path=os.path.join(save_dir, f"{idx+1:08d}.jpg"),
                update_alpha=float(getattr(step_result, "update_alpha", 1.0)),
                reason=str(getattr(step_result, "reason", "na")),
            )

    pred_t = torch.tensor(np.stack(pred_boxes), dtype=torch.float32)
    gt_t = torch.tensor(gt_boxes[:len(pred_boxes)], dtype=torch.float32)
    ious = matched_box_iou(box_xywh_to_xyxy(pred_t), box_xywh_to_xyxy(gt_t)).cpu().numpy()

    mean_iou = float(np.mean(ious))
    last_iou = float(ious[-1])
    avg_score = float(np.mean(frame_scores))
    avg_final_conf = float(np.mean(frame_final_confs))
    num_rejects = int(np.sum(reject_flags))

    max_reject_streak = 0
    cur = 0
    for r in reject_flags:
        if r == 1:
            cur += 1
            max_reject_streak = max(max_reject_streak, cur)
        else:
            cur = 0

    return {
        "sequence_dir": seq_dir,
        "num_frames": len(pred_boxes),
        "mean_iou": mean_iou,
        "last_iou": last_iou,
        "avg_score": avg_score,
        "avg_final_confidence": avg_final_conf,
        "num_rejects": num_rejects,
        "max_reject_streak": max_reject_streak,
        "final_reason": reasons[-1],
    }


@torch.no_grad()
def validate_online_style_full_video(model, device, cfg):
    model.eval()

    split_dir = os.path.join(cfg.data.data_root, cfg.data.val_split)
    seq_names = list_sequence_dirs(split_dir)
    max_sequences = int(getattr(cfg.train, "online_val_max_sequences", 10))
    seq_names = seq_names[:max_sequences]

    mean_iou_meter = AverageMeter("online_mean_iou")
    drift_rate_meter = AverageMeter("online_drift_rate")
    success_rate_meter = AverageMeter("online_success_rate")

    drift_iou_thr = float(getattr(cfg.train, "drift_iou_threshold", 0.2))
    num_done = 0

    for seq_name in seq_names:
        seq_dir = os.path.join(split_dir, seq_name)
        stats = run_fixed_mini_infer(
            model=model,
            cfg=cfg,
            device=device,
            seq_dir=seq_dir,
            save_dir=None,
            max_frames=None,
        )
        if stats is None:
            continue

        mean_iou_b = stats["mean_iou"]
        drift_rate_b = 1.0 if mean_iou_b < drift_iou_thr else 0.0
        success_rate_b = 1.0 if stats["last_iou"] >= drift_iou_thr else 0.0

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
# Train / val loops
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
    fixed_seq_dir: Optional[str],
    mini_infer_dir: str,
):
    model.train()

    loss_meter = AverageMeter("loss")
    cls_meter = AverageMeter("cls")
    l1_meter = AverageMeter("l1")
    giou_meter = AverageMeter("giou")
    recovery_cls_meter = AverageMeter("recovery_cls")
    recovery_iou_meter = AverageMeter("recovery_iou")
    backbone_cls_meter = AverageMeter("backbone_cls")
    backbone_score_meter = AverageMeter("backbone_score")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_target_meter = AverageMeter("score_tgt")
    alpha_meter = AverageMeter("alpha")
    final_conf_meter = AverageMeter("final_conf")

    num_batches = len(loader)
    skipped_batches = 0
    start_time = time.time()

    module_probe_interval = int(getattr(cfg.train, "module_probe_interval", 200))
    mini_infer_interval = int(getattr(cfg.train, "mini_infer_batch_interval", 200))
    save_module_probe = bool(getattr(cfg.train, "save_module_probe", True))

    for batch_idx, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=(cfg.train.amp and device.type == "cuda")):
            loss, loss_dict, final_outputs, final_target_boxes, stats, final_search_tensor, final_template_input = run_batch_rollout(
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
            continue
        if loss is None or (not torch.isfinite(loss)):
            skipped_batches += 1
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

        loss_meter.update(loss.item(), 1)
        cls_meter.update(loss_dict["loss_cls"].item(), 1)
        l1_meter.update(loss_dict["loss_l1"].item(), 1)
        giou_meter.update(loss_dict["loss_giou"].item(), 1)
        recovery_cls_meter.update(loss_dict.get("recovery_loss_cls", torch.tensor(0.0)).item(), 1)
        recovery_iou_meter.update(loss_dict.get("recovery_box_iou_mean", torch.tensor(0.0)).item(), 1)
        backbone_cls_meter.update(loss_dict.get("backbone_loss_cls", torch.tensor(0.0)).item(), 1)
        backbone_score_meter.update(loss_dict.get("backbone_loss_score", torch.tensor(0.0)).item(), 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_target_meter.update(stats["score_tgt"], 1)
        alpha_meter.update(stats["alpha"], 1)
        final_conf_meter.update(stats["final_confidence"], 1)

        eta = compute_eta(start_time, batch_idx, num_batches)
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"[Train] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"Cls {cls_meter.avg:.4f} | "
            f"L1 {l1_meter.avg:.4f} | "
            f"GIoU {giou_meter.avg:.4f} | "
            f"RecoveryCls {recovery_cls_meter.avg:.4f} | "
            f"RecoveryIoU {recovery_iou_meter.avg:.4f} | "
            f"BackboneCls {backbone_cls_meter.avg:.4f} | "
            f"BackboneScore {backbone_score_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_target_meter.avg:.4f} | "
            f"Alpha {alpha_meter.avg:.4f} | "
            f"FinalConf {final_conf_meter.avg:.4f} | "
            f"Skipped {skipped_batches} | "
            f"LR {lr_now:.6e} | ETA {eta}"
        )

        if batch_idx == 1 and final_outputs is not None and final_target_boxes is not None and final_search_tensor is not None:
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"train_epoch_{epoch:03d}.jpg")
            title = (
                f"Train E{epoch:03d} "
                f"IoU={stats['iou']:.3f} "
                f"ScoreRaw={final_outputs['pred_scores'].detach().sigmoid().mean().item():.3f} "
                f"Alpha={stats['alpha']:.3f} "
                f"FinalConf={stats['final_confidence']:.3f}"
            )
            draw_boxes_on_search_image(
                search_tensor=final_search_tensor,
                gt_box_norm=final_target_boxes[0].detach().cpu(),
                pred_box_norm=final_outputs["pred_boxes"][0].detach().cpu(),
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
            )

        if (
            save_module_probe
            and final_outputs is not None
            and final_target_boxes is not None
            and final_search_tensor is not None
            and final_template_input is not None
            and (batch_idx == 1 or batch_idx % module_probe_interval == 0)
        ):
            module_probe_dir = os.path.join(
                preview_dir,
                f"train_module_probe_epoch_{epoch:03d}_batch_{batch_idx:04d}",
            )
            save_module_probe_visualization(
                model=model,
                cfg=cfg,
                device=device,
                template_input=final_template_input,
                search_tensor=final_search_tensor,
                gt_box_norm=final_target_boxes[0].detach().cpu(),
                save_dir=module_probe_dir,
                prefix=f"train_e{epoch:03d}_b{batch_idx:04d}",
            )

        if fixed_seq_dir is not None and mini_infer_interval > 0 and (batch_idx % mini_infer_interval == 0):
            model.eval()
            mid_stats = run_fixed_mini_infer(
                model=model,
                cfg=cfg,
                device=device,
                seq_dir=fixed_seq_dir,
                save_dir=os.path.join(mini_infer_dir, f"epoch_{epoch:03d}_batch_{batch_idx:04d}")
                if bool(getattr(cfg.train, "mini_infer_visualize", False))
                else None,
                max_frames=None,
            )
            model.train()

            if mid_stats is not None:
                print(
                    f"[Mini Infer @ Batch | FULL VIDEO] Epoch {epoch:03d} | Batch {batch_idx:04d} | "
                    f"MeanIoU {mid_stats['mean_iou']:.4f} | "
                    f"LastIoU {mid_stats['last_iou']:.4f} | "
                    f"ScoreRaw {mid_stats['avg_score']:.4f} | "
                    f"FinalConf {mid_stats['avg_final_confidence']:.4f} | "
                    f"Rejects {mid_stats['num_rejects']} | "
                    f"MaxRejectStreak {mid_stats['max_reject_streak']} | "
                    f"Frames {mid_stats['num_frames']}"
                )

    return {
        "loss": loss_meter.avg,
        "cls": cls_meter.avg,
        "l1": l1_meter.avg,
        "giou": giou_meter.avg,
        "recovery_cls": recovery_cls_meter.avg,
        "recovery_iou": recovery_iou_meter.avg,
        "backbone_cls": backbone_cls_meter.avg,
        "backbone_score": backbone_score_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "score_tgt": score_target_meter.avg,
        "alpha": alpha_meter.avg,
        "final_confidence": final_conf_meter.avg,
        "skipped_batches": skipped_batches,
    }


@torch.no_grad()
def validate_one_epoch(model, criterion, loader, device, cfg, epoch: int, total_epochs: int, preview_dir: str):
    model.eval()

    loss_meter = AverageMeter("loss")
    cls_meter = AverageMeter("cls")
    l1_meter = AverageMeter("l1")
    giou_meter = AverageMeter("giou")
    recovery_cls_meter = AverageMeter("recovery_cls")
    recovery_iou_meter = AverageMeter("recovery_iou")
    backbone_cls_meter = AverageMeter("backbone_cls")
    backbone_score_meter = AverageMeter("backbone_score")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_target_meter = AverageMeter("score_tgt")
    alpha_meter = AverageMeter("alpha")
    final_conf_meter = AverageMeter("final_conf")

    num_batches = len(loader)
    start_time = time.time()
    skipped_batches = 0
    save_module_probe = bool(getattr(cfg.train, "save_module_probe", True))

    for batch_idx, batch in enumerate(loader, start=1):
        loss, loss_dict, final_outputs, final_target_boxes, stats, final_search_tensor, final_template_input = run_batch_rollout(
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
            continue
        if loss is None or (not torch.isfinite(loss)):
            skipped_batches += 1
            continue

        loss_meter.update(loss.item(), 1)
        cls_meter.update(loss_dict["loss_cls"].item(), 1)
        l1_meter.update(loss_dict["loss_l1"].item(), 1)
        giou_meter.update(loss_dict["loss_giou"].item(), 1)
        recovery_cls_meter.update(loss_dict.get("recovery_loss_cls", torch.tensor(0.0)).item(), 1)
        recovery_iou_meter.update(loss_dict.get("recovery_box_iou_mean", torch.tensor(0.0)).item(), 1)
        backbone_cls_meter.update(loss_dict.get("backbone_loss_cls", torch.tensor(0.0)).item(), 1)
        backbone_score_meter.update(loss_dict.get("backbone_loss_score", torch.tensor(0.0)).item(), 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_target_meter.update(stats["score_tgt"], 1)
        alpha_meter.update(stats["alpha"], 1)
        final_conf_meter.update(stats["final_confidence"], 1)

        eta = compute_eta(start_time, batch_idx, num_batches)
        print(
            f"[Valid] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"Cls {cls_meter.avg:.4f} | "
            f"L1 {l1_meter.avg:.4f} | "
            f"GIoU {giou_meter.avg:.4f} | "
            f"RecoveryCls {recovery_cls_meter.avg:.4f} | "
            f"RecoveryIoU {recovery_iou_meter.avg:.4f} | "
            f"BackboneCls {backbone_cls_meter.avg:.4f} | "
            f"BackboneScore {backbone_score_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_target_meter.avg:.4f} | "
            f"Alpha {alpha_meter.avg:.4f} | "
            f"FinalConf {final_conf_meter.avg:.4f} | "
            f"Skipped {skipped_batches} | ETA {eta}"
        )

        if batch_idx == 1 and final_outputs is not None and final_target_boxes is not None and final_search_tensor is not None:
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"val_epoch_{epoch:03d}.jpg")
            title = (
                f"Val E{epoch:03d} "
                f"IoU={stats['iou']:.3f} "
                f"ScoreRaw={final_outputs['pred_scores'].detach().sigmoid().mean().item():.3f} "
                f"Alpha={stats['alpha']:.3f} "
                f"FinalConf={stats['final_confidence']:.3f}"
            )
            draw_boxes_on_search_image(
                search_tensor=final_search_tensor,
                gt_box_norm=final_target_boxes[0].detach().cpu(),
                pred_box_norm=final_outputs["pred_boxes"][0].detach().cpu(),
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
            )

        if (
            save_module_probe
            and batch_idx == 1
            and final_outputs is not None
            and final_target_boxes is not None
            and final_search_tensor is not None
            and final_template_input is not None
        ):
            module_probe_dir = os.path.join(preview_dir, f"val_module_probe_epoch_{epoch:03d}")
            save_module_probe_visualization(
                model=model,
                cfg=cfg,
                device=device,
                template_input=final_template_input,
                search_tensor=final_search_tensor,
                gt_box_norm=final_target_boxes[0].detach().cpu(),
                save_dir=module_probe_dir,
                prefix=f"val_e{epoch:03d}",
            )

    return {
        "loss": loss_meter.avg,
        "cls": cls_meter.avg,
        "l1": l1_meter.avg,
        "giou": giou_meter.avg,
        "recovery_cls": recovery_cls_meter.avg,
        "recovery_iou": recovery_iou_meter.avg,
        "backbone_cls": backbone_cls_meter.avg,
        "backbone_score": backbone_score_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "score_tgt": score_target_meter.avg,
        "alpha": alpha_meter.avg,
        "final_confidence": final_conf_meter.avg,
        "skipped_batches": skipped_batches,
    }


# =========================================================
# Scheduler / checkpoint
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


def save_checkpoint(model, optimizer, scheduler, scaler, epoch: int, history: Dict[str, List[float]], save_path: str) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "history": history,
        },
        save_path,
    )


def init_empty_history() -> Dict[str, List[float]]:
    return {
        "train_loss": [],
        "train_iou": [],
        "train_score": [],
        "train_score_tgt": [],
        "train_alpha": [],
        "train_final_confidence": [],
        "train_recovery_cls": [],
        "train_recovery_iou": [],
        "train_backbone_cls": [],
        "train_backbone_score": [],
        "val_loss": [],
        "val_iou": [],
        "val_score": [],
        "val_score_tgt": [],
        "val_alpha": [],
        "val_final_confidence": [],
        "val_recovery_cls": [],
        "val_recovery_iou": [],
        "val_backbone_cls": [],
        "val_backbone_score": [],
        "online_val_mean_iou": [],
        "online_val_drift_rate": [],
        "online_val_success_rate": [],
        "mini_infer_mean_iou": [],
        "mini_infer_last_iou": [],
        "mini_infer_avg_score": [],
        "mini_infer_avg_final_confidence": [],
        "mini_infer_rejects": [],
        "mini_infer_max_reject_streak": [],
        "lr": [],
    }


# =========================================================
# Main
# =========================================================

def main():
    _ = parse_args()
    cfg = get_config()
    set_seed(cfg.train.seed)

    device = get_device()
    print(f"[Device] {device}")

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    vis_dir = os.path.join(exp_dir, "visualizations")
    mini_infer_dir = os.path.join(exp_dir, "mini_infer")

    ensure_dir(exp_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)
    ensure_dir(mini_infer_dir)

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

    fixed_seq_dir = build_fixed_mini_infer_sequence(cfg, split="val")
    if fixed_seq_dir is not None:
        print(f"[Mini Infer Sequence] {fixed_seq_dir}")
    else:
        print("[Mini Infer Sequence] not found")

    history = init_empty_history()
    global_start_time = time.time()

    for epoch in range(1, cfg.train.epochs + 1):
        print("\n" + "=" * 120)
        print(f"[Epoch {epoch:03d}/{cfg.train.epochs:03d}] START")
        print("=" * 120)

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
            fixed_seq_dir=fixed_seq_dir,
            mini_infer_dir=mini_infer_dir,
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
        if bool(getattr(cfg.train, "use_online_validation", True)):
            online_val_stats = validate_online_style_full_video(
                model=model,
                device=device,
                cfg=cfg,
            )

        mini_infer_stats = {
            "sequence_dir": "",
            "num_frames": 0,
            "mean_iou": 0.0,
            "last_iou": 0.0,
            "avg_score": 0.0,
            "avg_final_confidence": 0.0,
            "num_rejects": 0,
            "max_reject_streak": 0,
            "final_reason": "",
        }
        if fixed_seq_dir is not None:
            epoch_mini_dir = os.path.join(mini_infer_dir, f"epoch_{epoch:03d}")
            mini_infer_stats = run_fixed_mini_infer(
                model=model,
                cfg=cfg,
                device=device,
                seq_dir=fixed_seq_dir,
                save_dir=epoch_mini_dir if bool(getattr(cfg.train, "mini_infer_visualize", True)) else None,
                max_frames=getattr(cfg.train, "mini_infer_max_frames", None),
            ) or mini_infer_stats

        scheduler.step()

        epoch_time = time.time() - epoch_start
        total_elapsed = time.time() - global_start_time
        remaining = (total_elapsed / max(epoch, 1)) * (cfg.train.epochs - epoch)

        history["train_loss"].append(train_stats["loss"])
        history["train_iou"].append(train_stats["iou"])
        history["train_score"].append(train_stats["score"])
        history["train_score_tgt"].append(train_stats["score_tgt"])
        history["train_alpha"].append(train_stats["alpha"])
        history["train_final_confidence"].append(train_stats["final_confidence"])
        history["train_recovery_cls"].append(train_stats["recovery_cls"])
        history["train_recovery_iou"].append(train_stats["recovery_iou"])
        history["train_backbone_cls"].append(train_stats["backbone_cls"])
        history["train_backbone_score"].append(train_stats["backbone_score"])

        history["val_loss"].append(val_stats["loss"])
        history["val_iou"].append(val_stats["iou"])
        history["val_score"].append(val_stats["score"])
        history["val_score_tgt"].append(val_stats["score_tgt"])
        history["val_alpha"].append(val_stats["alpha"])
        history["val_final_confidence"].append(val_stats["final_confidence"])
        history["val_recovery_cls"].append(val_stats["recovery_cls"])
        history["val_recovery_iou"].append(val_stats["recovery_iou"])
        history["val_backbone_cls"].append(val_stats["backbone_cls"])
        history["val_backbone_score"].append(val_stats["backbone_score"])

        history["online_val_mean_iou"].append(online_val_stats["mean_iou"])
        history["online_val_drift_rate"].append(online_val_stats["drift_rate"])
        history["online_val_success_rate"].append(online_val_stats["success_rate"])

        history["mini_infer_mean_iou"].append(mini_infer_stats["mean_iou"])
        history["mini_infer_last_iou"].append(mini_infer_stats["last_iou"])
        history["mini_infer_avg_score"].append(mini_infer_stats["avg_score"])
        history["mini_infer_avg_final_confidence"].append(mini_infer_stats["avg_final_confidence"])
        history["mini_infer_rejects"].append(float(mini_infer_stats["num_rejects"]))
        history["mini_infer_max_reject_streak"].append(float(mini_infer_stats["max_reject_streak"]))

        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, os.path.join(ckpt_dir, "latest.pth"))
        save_checkpoint(
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            history,
            os.path.join(
                ckpt_dir,
                f"epoch_{epoch:03d}_valIoU_{val_stats['iou']:.4f}_valLoss_{val_stats['loss']:.4f}.pth",
            ),
        )

        with open(os.path.join(exp_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print("-" * 120)
        print(
            f"[Epoch {epoch:03d}/{cfg.train.epochs:03d}] "
            f"Time {format_time(epoch_time)} | "
            f"Total Elapsed {format_time(total_elapsed)} | "
            f"Remaining {format_time(remaining)}"
        )
        print(
            f"[Train] Loss {train_stats['loss']:.4f} | "
            f"IoU {train_stats['iou']:.4f} | "
            f"ScoreRaw {train_stats['score']:.4f} | "
            f"ScoreTgt {train_stats['score_tgt']:.4f} | "
            f"Alpha {train_stats['alpha']:.4f} | "
            f"FinalConf {train_stats['final_confidence']:.4f} | "
            f"RecoveryCls {train_stats['recovery_cls']:.4f} | "
            f"RecoveryIoU {train_stats['recovery_iou']:.4f} | "
            f"BackboneCls {train_stats['backbone_cls']:.4f} | "
            f"BackboneScore {train_stats['backbone_score']:.4f}"
        )
        print(
            f"[Valid] Loss {val_stats['loss']:.4f} | "
            f"IoU {val_stats['iou']:.4f} | "
            f"ScoreRaw {val_stats['score']:.4f} | "
            f"ScoreTgt {val_stats['score_tgt']:.4f} | "
            f"Alpha {val_stats['alpha']:.4f} | "
            f"FinalConf {val_stats['final_confidence']:.4f} | "
            f"RecoveryCls {val_stats['recovery_cls']:.4f} | "
            f"RecoveryIoU {val_stats['recovery_iou']:.4f} | "
            f"BackboneCls {val_stats['backbone_cls']:.4f} | "
            f"BackboneScore {val_stats['backbone_score']:.4f}"
        )
        print(
            f"[Online Val | FULL VIDEO] MeanIoU {online_val_stats['mean_iou']:.4f} | "
            f"DriftRate {online_val_stats['drift_rate']:.4f} | "
            f"NoResetSuccess {online_val_stats['success_rate']:.4f} | "
            f"Seqs {online_val_stats['num_sequences']}"
        )
        print(
            f"[Mini Infer | FULL VIDEO] MeanIoU {mini_infer_stats['mean_iou']:.4f} | "
            f"LastIoU {mini_infer_stats['last_iou']:.4f} | "
            f"ScoreRaw {mini_infer_stats['avg_score']:.4f} | "
            f"FinalConf {mini_infer_stats['avg_final_confidence']:.4f} | "
            f"Rejects {mini_infer_stats['num_rejects']} | "
            f"MaxRejectStreak {mini_infer_stats['max_reject_streak']} | "
            f"Frames {mini_infer_stats['num_frames']}"
        )
        print(f"[LR] {optimizer.param_groups[0]['lr']:.6e}")
        print("-" * 120)

    print("\nTraining completed.")


if __name__ == "__main__":
    main()