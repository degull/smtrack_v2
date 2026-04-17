""" # VER1 train&infer 1:1 matching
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
from tools.tracking_step import (
    ensure_pil_rgb,
    preprocess_crop_to_model_tensor,
    sample_target,
    tracking_step,
    box_xywh_to_image_cxcywh_norm,
    get_tracking_policy_params,
    xywh_to_xyxy_np,
)
from utils.bbox_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy, matched_box_iou
from utils.misc import (
    AverageMeter,
    compute_eta,
    ensure_dir,
    format_time,
    get_device,
    set_seed,
)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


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


def compute_batch_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
    target_xyxy = box_cxcywh_to_xyxy(target_boxes)
    return matched_box_iou(pred_xyxy, target_xyxy).clamp(0.0, 1.0)


def build_quality_targets(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        iou = compute_batch_iou(pred_boxes.detach(), target_boxes.detach())
        valid = valid_mask.float().view(-1)
        quality = (iou * valid).unsqueeze(-1)
    return quality


def compute_temporal_smoothness_loss(
    pred_box_seq: torch.Tensor,
    valid_seq: Optional[torch.Tensor],
    center_weight: float = 1.0,
    size_weight: float = 0.25,
) -> torch.Tensor:
    if pred_box_seq.size(1) <= 1:
        return pred_box_seq.new_zeros(())

    centers = pred_box_seq[..., :2]
    sizes = pred_box_seq[..., 2:]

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


def get_teacher_force_prob_for_epoch(cfg, epoch: int) -> float:
    if not bool(getattr(cfg.train, "use_teacher_force_schedule", True)):
        return float(getattr(cfg.train, "teacher_force_prob", 0.3))

    p_start = float(getattr(cfg.train, "teacher_force_prob_start", 0.5))
    p_mid = float(getattr(cfg.train, "teacher_force_prob_mid", 0.3))
    p_end = float(getattr(cfg.train, "teacher_force_prob_end", 0.1))
    mid_epoch = int(getattr(cfg.train, "teacher_force_mid_epoch", 40))
    end_epoch = int(getattr(cfg.train, "teacher_force_end_epoch", 80))

    if epoch <= mid_epoch:
        return p_start
    if epoch <= end_epoch:
        return p_mid
    return p_end


def build_temporal_weights(seq_len: int, cfg, device: torch.device) -> torch.Tensor:
    raw = tuple(getattr(cfg.train, "temporal_loss_weights", (0.10, 0.15, 0.20, 0.25, 0.30)))
    if len(raw) == seq_len:
        w = torch.tensor(raw, device=device, dtype=torch.float32)
        return w / w.sum().clamp_min(1e-6)
    w = torch.ones(seq_len, device=device, dtype=torch.float32)
    return w / w.sum().clamp_min(1e-6)


def stabilize_state_list(h_prev_list, cfg):
    if h_prev_list is None:
        return None
    if not bool(getattr(cfg.train, "use_state_stability", True)):
        return h_prev_list

    clip_value = float(getattr(cfg.train, "state_clip_value", 10.0))
    norm_clip_value = float(getattr(cfg.train, "state_norm_clip_value", 200.0))
    eps = float(getattr(cfg.train, "state_stability_eps", 1e-6))

    def _stabilize(x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x, min=-clip_value, max=clip_value)
        flat = x.flatten(start_dim=1)
        norms = torch.norm(flat, dim=1, keepdim=True).clamp_min(eps)
        scale = torch.clamp(norm_clip_value / norms, max=1.0)
        return (flat * scale).view_as(x)

    if isinstance(h_prev_list, (list, tuple)):
        out = []
        for x in h_prev_list:
            if torch.is_tensor(x):
                if not torch.isfinite(x).all():
                    return None
                out.append(_stabilize(x))
            else:
                out.append(x)
        return out

    if torch.is_tensor(h_prev_list):
        if not torch.isfinite(h_prev_list).all():
            return None
        return _stabilize(h_prev_list)

    return h_prev_list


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


def maybe_reset_state_list(h_prev_list, cfg):
    if h_prev_list is None:
        return None
    thr = float(getattr(cfg.train, "state_reset_threshold", 1000.0))
    if compute_state_norm(h_prev_list) > thr:
        return None
    return h_prev_list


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
    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)
    final_aux_weight = float(getattr(cfg.train, "final_box_aux_weight", 0.5))
    teacher_force_prob = get_teacher_force_prob_for_epoch(cfg, epoch)
    max_templates = int(cfg.data.num_templates)
    keep_initial_template = bool(getattr(cfg.train, "keep_initial_template", True))
    params = get_tracking_policy_params(cfg)

    template_memory = template_tensor_to_memory_list(template.detach().cpu())
    current_box_xywh = init_box_xywh.detach().cpu().numpy().astype(np.float32)
    h_prev_list = None

    seq_weights = build_temporal_weights(len(search_image_paths), cfg, device=device)

    step_losses, step_cls, step_l1, step_giou = [], [], [], []
    step_ious, step_scores, step_score_targets, step_final_aux = [], [], [], []
    step_alphas, step_final_confs = [], []
    pred_box_seq = []

    final_outputs = None
    final_target_boxes = None
    final_search_tensor_for_vis = None
    last_step_result = None

    reject_streak = 0
    accept_streak = 0

    for t, img_path in enumerate(search_image_paths):
        h_prev_list = stabilize_state_list(maybe_reset_state_list(h_prev_list, cfg), cfg)

        img = ensure_pil_rgb(Image.open(img_path).convert("RGB"))
        img_w, img_h = img.size
        gt_box_xywh = gt_box_seq[t].detach().cpu().numpy().astype(np.float32)

        template_input_t = template_memory_to_input(template_memory).to(device)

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
        )

        outputs = step_result.outputs
        pred_boxes_t = outputs["pred_boxes"]
        pred_scores_t = outputs["pred_scores"]
        pred_score = step_result.pred_score

        target_box_norm_np = build_target_box_norm_in_crop(gt_box_xywh, step_result.crop_info)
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

        aux_final_loss_t = final_box_aux_loss(
            final_box_xywh=step_result.final_box_xywh,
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
        step_alphas.append(torch.tensor(step_result.update_alpha, device=device))
        step_final_confs.append(torch.tensor(step_result.final_confidence, device=device))

        with torch.no_grad():
            step_ious.append(compute_batch_iou(pred_boxes_t.detach(), target_boxes_t.detach()).mean())
            step_scores.append(pred_scores_t.detach().sigmoid().mean())
            step_score_targets.append(target_scores_t.detach().mean())

        pred_box_seq.append(pred_boxes_t)
        current_box_xywh = step_result.final_box_xywh.copy()
        h_prev_list = step_result.h_prev_list_next
        reject_streak = step_result.reject_streak_next
        accept_streak = step_result.accept_streak_next

        if (
            pred_score >= params.template_update_score_threshold
            and reject_streak == 0
            and params.template_update_interval > 0
            and ((t + 1) % params.template_update_interval == 0)
        ):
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

        final_outputs = outputs
        final_target_boxes = target_boxes_t
        final_search_tensor_for_vis = step_result.search_tensor
        last_step_result = step_result

    weighted_loss = torch.stack(step_losses) * seq_weights
    total_loss = weighted_loss.sum()

    agg_loss_dict = {
        "loss_cls": (torch.stack(step_cls) * seq_weights).sum(),
        "loss_l1": (torch.stack(step_l1) * seq_weights).sum(),
        "loss_giou": (torch.stack(step_giou) * seq_weights).sum(),
        "loss_final_aux": (torch.stack(step_final_aux) * seq_weights).sum(),
    }

    temporal_loss = torch.tensor(0.0, device=device)
    if bool(getattr(cfg.train, "use_temporal_loss", True)) and len(pred_box_seq) > 1:
        pred_box_seq_t = torch.stack(pred_box_seq, dim=1)
        temporal_loss = compute_temporal_smoothness_loss(
            pred_box_seq=pred_box_seq_t,
            valid_seq=valid_seq.unsqueeze(0).to(device),
            center_weight=float(getattr(cfg.train, "temporal_center_weight", 1.0)),
            size_weight=float(getattr(cfg.train, "temporal_size_weight", 0.25)),
        )
        total_loss = total_loss + float(getattr(cfg.train, "temporal_loss_weight", 0.3)) * temporal_loss

    stats = {
        "iou": float((torch.stack(step_ious) * seq_weights).sum().item()),
        "score": float((torch.stack(step_scores) * seq_weights).sum().item()),
        "score_tgt": float((torch.stack(step_score_targets) * seq_weights).sum().item()),
        "alpha": float((torch.stack(step_alphas) * seq_weights).sum().item()),
        "final_confidence": float((torch.stack(step_final_confs) * seq_weights).sum().item()),
        "seq_len": len(search_image_paths),
        "state_norm": compute_state_norm(h_prev_list),
        "teacher_force_prob": float(teacher_force_prob),
        "temporal_loss": float(temporal_loss.item()),
        "final_search_tensor_for_vis": final_search_tensor_for_vis,
        "last_step_result": last_step_result,
        "skip_batch": False,
    }

    return total_loss, agg_loss_dict, final_outputs, final_target_boxes, stats


def parse_temporal_batch(batch: Dict[str, Any]):
    return (
        batch["template"],
        batch["init_box_xywh"].float(),
        batch["search_gt_bbox_xywh_seq"].float(),
        batch["valid_seq"].float(),
        batch["search_image_paths_str"],
    )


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

    first_img = ensure_pil_rgb(Image.open(image_paths[0]).convert("RGB"))
    first_box = gt_boxes[0].copy()

    template_crop, _ = sample_target(
        first_img,
        first_box,
        search_area_factor=cfg.data.template_factor,
        output_size=cfg.model.template_size,
    )
    template_t = preprocess_crop_to_model_tensor(template_crop, mean, std, device=device)

    max_templates = int(cfg.data.num_templates)
    template_memory = [template_t.clone() for _ in range(max_templates)]

    current_box_xywh = first_box.copy()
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
        img = ensure_pil_rgb(Image.open(image_paths[idx]).convert("RGB"))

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
        )

        current_box_xywh = step_result.final_box_xywh.copy()
        h_prev_list = step_result.h_prev_list_next
        reject_streak = step_result.reject_streak_next
        accept_streak = step_result.accept_streak_next

        pred_boxes.append(current_box_xywh.copy())
        frame_scores.append(float(step_result.pred_score))
        frame_final_confs.append(float(step_result.final_confidence))
        reject_flags.append(1 if step_result.hard_reject else 0)
        reasons.append(step_result.reason)

        if (
            step_result.pred_score >= params.template_update_score_threshold
            and reject_streak == 0
            and params.template_update_interval > 0
            and (idx % params.template_update_interval) == 0
        ):
            new_template_crop, _ = sample_target(
                img,
                current_box_xywh,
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
                score_raw=float(step_result.pred_score),
                final_conf=float(step_result.final_confidence),
                save_path=os.path.join(save_dir, f"{idx+1:08d}.jpg"),
                update_alpha=float(step_result.update_alpha),
                reason=step_result.reason,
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


def run_batch_rollout(model, criterion, batch, cfg, device, epoch: int, is_train: bool):
    template_batch, init_box_batch, gt_seq_batch, valid_seq_batch, paths_blob_batch = parse_temporal_batch(batch)
    batch_size = template_batch.shape[0]

    loss_list, cls_list, l1_list, giou_list = [], [], [], []
    iou_list, score_list, score_tgt_list = [], [], []
    alpha_list, final_conf_list = [], []
    seq_len_list, state_norm_list, temp_loss_list, tf_prob_list = [], [], [], []

    final_outputs_any = None
    final_target_any = None
    final_search_tensor_any = None
    last_step_result_any = None
    skipped = 0

    for b in range(batch_size):
        paths_b = split_paths(paths_blob_batch[b])
        loss_b, loss_dict_b, final_outputs_b, final_target_b, stats_b = run_one_sequence_rollout(
            model=model,
            criterion=criterion,
            template=template_batch[b],
            init_box_xywh=init_box_batch[b],
            search_image_paths=paths_b,
            gt_box_seq=gt_seq_batch[b],
            valid_seq=valid_seq_batch[b],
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
        alpha_list.append(torch.tensor(stats_b["alpha"], device=device))
        final_conf_list.append(torch.tensor(stats_b["final_confidence"], device=device))
        seq_len_list.append(torch.tensor(float(stats_b["seq_len"]), device=device))
        state_norm_list.append(torch.tensor(stats_b["state_norm"], device=device))
        temp_loss_list.append(torch.tensor(stats_b["temporal_loss"], device=device))
        tf_prob_list.append(torch.tensor(stats_b["teacher_force_prob"], device=device))

        final_outputs_any = final_outputs_b
        final_target_any = final_target_b
        final_search_tensor_any = stats_b.get("final_search_tensor_for_vis", None)
        last_step_result_any = stats_b.get("last_step_result", None)

    if len(loss_list) == 0:
        return None, None, None, None, {"skip_batch": True, "skip_reason": "all_samples_skipped"}, None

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
        "alpha": float(torch.stack(alpha_list).mean().item()),
        "final_confidence": float(torch.stack(final_conf_list).mean().item()),
        "seq_len": float(torch.stack(seq_len_list).mean().item()),
        "state_norm": float(torch.stack(state_norm_list).mean().item()),
        "teacher_force_prob": float(torch.stack(tf_prob_list).mean().item()),
        "temporal_loss": float(torch.stack(temp_loss_list).mean().item()),
        "last_step_result": last_step_result_any,
        "skip_batch": False,
        "skipped_samples": skipped,
    }
    return out_loss, out_dict, final_outputs_any, final_target_any, stats, final_search_tensor_any


@torch.no_grad()
def run_mid_batch_mini_infer(
    model,
    cfg,
    device: torch.device,
    fixed_seq_dir: Optional[str],
    batch_idx: int,
    epoch: int,
    mini_infer_dir: str,
):
    if fixed_seq_dir is None:
        return None

    save_vis = bool(getattr(cfg.train, "mini_infer_visualize", False))
    max_frames = int(getattr(cfg.train, "mini_infer_max_frames", 7))
    save_dir = None
    if save_vis:
        save_dir = os.path.join(mini_infer_dir, f"epoch_{epoch:03d}_batch_{batch_idx:04d}")

    return run_fixed_mini_infer(
        model=model,
        cfg=cfg,
        device=device,
        seq_dir=fixed_seq_dir,
        save_dir=save_dir,
        max_frames=max_frames,
    )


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
    fixed_seq_dir: Optional[str],
    mini_infer_dir: str,
):
    model.train()

    loss_meter = AverageMeter("loss")
    cls_meter = AverageMeter("cls")
    l1_meter = AverageMeter("l1")
    giou_meter = AverageMeter("giou")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_target_meter = AverageMeter("score_tgt")
    alpha_meter = AverageMeter("alpha")
    final_conf_meter = AverageMeter("final_conf")
    seq_len_meter = AverageMeter("seq_len")
    state_norm_meter = AverageMeter("state_norm")
    temp_loss_meter = AverageMeter("temp_loss")
    tf_prob_meter = AverageMeter("tf_prob")

    num_batches = len(loader)
    skipped_batches = 0
    mini_infer_interval = int(getattr(cfg.train, "mini_infer_batch_interval", 200))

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

        pred_boxes = final_outputs["pred_boxes"]
        pred_scores = final_outputs["pred_scores"]

        loss_meter.update(loss.item(), 1)
        cls_meter.update(loss_dict["loss_cls"].item(), 1)
        l1_meter.update(loss_dict["loss_l1"].item(), 1)
        giou_meter.update(loss_dict["loss_giou"].item(), 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_target_meter.update(stats["score_tgt"], 1)
        alpha_meter.update(stats["alpha"], 1)
        final_conf_meter.update(stats["final_confidence"], 1)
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
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_target_meter.avg:.4f} | "
            f"Alpha {alpha_meter.avg:.4f} | "
            f"FinalConf {final_conf_meter.avg:.4f} | "
            f"Temp {temp_loss_meter.avg:.4f} | "
            f"TFProb {tf_prob_meter.avg:.3f} | "
            f"SeqLen {seq_len_meter.avg:.2f} | "
            f"StateNorm {state_norm_meter.avg:.4f} | "
            f"Skipped {skipped_batches} | "
            f"LR {lr_now:.6e} | ETA {epoch_eta}"
        )

        if batch_idx == 1 and final_outputs is not None and final_target_boxes is not None and final_search_tensor is not None:
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"train_epoch_{epoch:03d}.jpg")
            title = (
                f"Train E{epoch:03d} "
                f"IoU={stats['iou']:.3f} "
                f"ScoreRaw={pred_scores.detach().sigmoid().mean().item():.3f} "
                f"Alpha={stats['alpha']:.3f} "
                f"FinalConf={stats['final_confidence']:.3f}"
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

        if fixed_seq_dir is not None and mini_infer_interval > 0 and (batch_idx % mini_infer_interval == 0):
            model.eval()
            mid_stats = run_mid_batch_mini_infer(
                model=model,
                cfg=cfg,
                device=device,
                fixed_seq_dir=fixed_seq_dir,
                batch_idx=batch_idx,
                epoch=epoch,
                mini_infer_dir=mini_infer_dir,
            )
            model.train()

            if mid_stats is not None:
                print(
                    f"[Mini Infer @ Batch] Epoch {epoch:03d} | Batch {batch_idx:04d} | "
                    f"MeanIoU {mid_stats['mean_iou']:.4f} | "
                    f"LastIoU {mid_stats['last_iou']:.4f} | "
                    f"ScoreRaw {mid_stats['avg_score']:.4f} | "
                    f"FinalConf {mid_stats['avg_final_confidence']:.4f} | "
                    f"Rejects {mid_stats['num_rejects']} | "
                    f"MaxRejectStreak {mid_stats['max_reject_streak']}"
                )

    return {
        "loss": loss_meter.avg,
        "cls": cls_meter.avg,
        "l1": l1_meter.avg,
        "giou": giou_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "alpha": alpha_meter.avg,
        "final_confidence": final_conf_meter.avg,
        "seq_len": seq_len_meter.avg,
        "state_norm": state_norm_meter.avg,
        "temporal_loss": temp_loss_meter.avg,
        "teacher_force_prob": tf_prob_meter.avg,
        "skipped_batches": skipped_batches,
    }


@torch.no_grad()
def validate_one_epoch(model, criterion, loader, device, cfg, epoch: int, total_epochs: int, preview_dir: str):
    model.eval()

    loss_meter = AverageMeter("loss")
    cls_meter = AverageMeter("cls")
    l1_meter = AverageMeter("l1")
    giou_meter = AverageMeter("giou")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_target_meter = AverageMeter("score_tgt")
    alpha_meter = AverageMeter("alpha")
    final_conf_meter = AverageMeter("final_conf")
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
            continue
        if loss is None or (not torch.isfinite(loss)):
            skipped_batches += 1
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
        alpha_meter.update(stats["alpha"], 1)
        final_conf_meter.update(stats["final_confidence"], 1)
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
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_target_meter.avg:.4f} | "
            f"Alpha {alpha_meter.avg:.4f} | "
            f"FinalConf {final_conf_meter.avg:.4f} | "
            f"Temp {temp_loss_meter.avg:.4f} | "
            f"SeqLen {seq_len_meter.avg:.2f} | "
            f"StateNorm {state_norm_meter.avg:.4f} | "
            f"Skipped {skipped_batches} | ETA {eta}"
        )

        if batch_idx == 1 and final_outputs is not None and final_target_boxes is not None and final_search_tensor is not None:
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"val_epoch_{epoch:03d}.jpg")
            title = (
                f"Val E{epoch:03d} "
                f"IoU={stats['iou']:.3f} "
                f"ScoreRaw={pred_scores.detach().sigmoid().mean().item():.3f} "
                f"Alpha={stats['alpha']:.3f} "
                f"FinalConf={stats['final_confidence']:.3f}"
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
        "alpha": alpha_meter.avg,
        "final_confidence": final_conf_meter.avg,
        "seq_len": seq_len_meter.avg,
        "state_norm": state_norm_meter.avg,
        "temporal_loss": temp_loss_meter.avg,
        "skipped_batches": skipped_batches,
    }


@torch.no_grad()
def validate_online_style(model, loader, device, cfg, epoch: int):
    model.eval()

    mean_iou_meter = AverageMeter("online_mean_iou")
    drift_rate_meter = AverageMeter("online_drift_rate")
    success_rate_meter = AverageMeter("online_success_rate")

    drift_iou_thr = float(getattr(cfg.train, "drift_iou_threshold", 0.2))
    drift_patience = int(getattr(cfg.train, "drift_patience", 3))
    max_batches = int(getattr(cfg.train, "online_val_max_sequences", 50))
    criterion = build_tracking_loss_from_config(cfg).to(device)

    num_done = 0
    for batch in loader:
        if num_done >= max_batches:
            break

        template_batch, init_box_batch, gt_seq_batch, valid_seq_batch, paths_blob_batch = parse_temporal_batch(batch)
        B = template_batch.shape[0]

        for b in range(B):
            if num_done >= max_batches:
                break
            paths_b = split_paths(paths_blob_batch[b])

            _, _, _, _, stats = run_one_sequence_rollout(
                model=model,
                criterion=criterion,
                template=template_batch[b],
                init_box_xywh=init_box_batch[b],
                search_image_paths=paths_b,
                gt_box_seq=gt_seq_batch[b],
                valid_seq=valid_seq_batch[b],
                cfg=cfg,
                device=device,
                epoch=epoch,
                is_train=False,
            )
            if stats is None or stats.get("skip_batch", False):
                continue

            mean_iou_b = stats["iou"]
            drift_rate_b = 1.0 if mean_iou_b < drift_iou_thr else 0.0
            success_rate_b = 0.0 if drift_rate_b > 0.5 and drift_patience <= 1 else 1.0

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
    _save_curve(history["train_score"], history["val_score"], "Training / Validation ScoreRaw", "ScoreRaw", "score_curve.png", "train_score", "val_score")
    _save_curve(history["train_final_confidence"], history["val_final_confidence"], "Training / Validation Final Confidence", "Final Confidence", "final_conf_curve.png", "train_final_conf", "val_final_conf")
    _save_curve(history["online_val_mean_iou"], history["mini_infer_mean_iou"], "Online Val / Mini Infer Mean IoU", "Mean IoU", "tracking_quality_curve.png", "online_val_mean_iou", "mini_infer_mean_iou")

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["online_val_drift_rate"], label="online_val_drift_rate")
    plt.plot(epochs, history["mini_infer_rejects"], label="mini_infer_rejects")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Drift / Reject Trend")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "drift_reject_curve.png"))
    plt.close()


def main():
    cfg = get_config()
    set_seed(cfg.train.seed)

    device = get_device()
    print(f"[Device] {device}")

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    vis_dir = os.path.join(exp_dir, "visualizations")
    curve_dir = os.path.join(exp_dir, "curves")
    mini_infer_dir = os.path.join(exp_dir, "mini_infer")

    ensure_dir(exp_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)
    ensure_dir(curve_dir)
    ensure_dir(mini_infer_dir)

    train_dataset = GOT10KTrackingDataset(cfg=cfg, split="train", transform=None, normalize=True)
    val_dataset = GOT10KTrackingDataset(cfg=cfg, split="val", transform=None, normalize=True)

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

    history = {
        "train_loss": [],
        "train_iou": [],
        "train_score": [],
        "train_alpha": [],
        "train_final_confidence": [],
        "train_state_norm": [],
        "val_loss": [],
        "val_iou": [],
        "val_score": [],
        "val_alpha": [],
        "val_final_confidence": [],
        "val_state_norm": [],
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

    best_val_iou = -1.0
    best_online_mean_iou = -1.0
    best_mini_infer_mean_iou = -1.0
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
            epoch_start_time=epoch_start,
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
            online_val_stats = validate_online_style(
                model=model,
                loader=val_loader,
                device=device,
                cfg=cfg,
                epoch=epoch,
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
            mini_seq_save_dir = os.path.join(mini_infer_dir, f"epoch_{epoch:03d}")
            mini_infer_stats = run_fixed_mini_infer(
                model=model,
                cfg=cfg,
                device=device,
                seq_dir=fixed_seq_dir,
                save_dir=mini_seq_save_dir if bool(getattr(cfg.train, "mini_infer_visualize", False)) else None,
                max_frames=int(getattr(cfg.train, "mini_infer_max_frames", 7)),
            ) or mini_infer_stats

        scheduler.step()

        epoch_time = time.time() - epoch_start
        total_elapsed = time.time() - global_start_time
        remaining = (total_elapsed / epoch) * (cfg.train.epochs - epoch)

        history["train_loss"].append(train_stats["loss"])
        history["train_iou"].append(train_stats["iou"])
        history["train_score"].append(train_stats["score"])
        history["train_alpha"].append(train_stats["alpha"])
        history["train_final_confidence"].append(train_stats["final_confidence"])
        history["train_state_norm"].append(train_stats["state_norm"])

        history["val_loss"].append(val_stats["loss"])
        history["val_iou"].append(val_stats["iou"])
        history["val_score"].append(val_stats["score"])
        history["val_alpha"].append(val_stats["alpha"])
        history["val_final_confidence"].append(val_stats["final_confidence"])
        history["val_state_norm"].append(val_stats["state_norm"])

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
            f"IoU {train_stats['iou']:.4f} | "
            f"ScoreRaw {train_stats['score']:.4f} | "
            f"Alpha {train_stats['alpha']:.4f} | "
            f"FinalConf {train_stats['final_confidence']:.4f} | "
            f"StateNorm {train_stats['state_norm']:.4f}"
        )
        print(
            f"[Valid] Loss {val_stats['loss']:.4f} | "
            f"IoU {val_stats['iou']:.4f} | "
            f"ScoreRaw {val_stats['score']:.4f} | "
            f"Alpha {val_stats['alpha']:.4f} | "
            f"FinalConf {val_stats['final_confidence']:.4f} | "
            f"StateNorm {val_stats['state_norm']:.4f}"
        )
        print(
            f"[Online Val] MeanIoU {online_val_stats['mean_iou']:.4f} | "
            f"DriftRate {online_val_stats['drift_rate']:.4f} | "
            f"NoResetSuccess {online_val_stats['success_rate']:.4f} | "
            f"Seqs {online_val_stats['num_sequences']}"
        )
        print(
            f"[Mini Infer] MeanIoU {mini_infer_stats['mean_iou']:.4f} | "
            f"LastIoU {mini_infer_stats['last_iou']:.4f} | "
            f"ScoreRaw {mini_infer_stats['avg_score']:.4f} | "
            f"FinalConf {mini_infer_stats['avg_final_confidence']:.4f} | "
            f"Rejects {mini_infer_stats['num_rejects']} | "
            f"MaxRejectStreak {mini_infer_stats['max_reject_streak']} | "
            f"Frames {mini_infer_stats['num_frames']}"
        )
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
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, os.path.join(ckpt_dir, "best.pth"))

        if online_val_stats["mean_iou"] > best_online_mean_iou:
            best_online_mean_iou = online_val_stats["mean_iou"]
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, os.path.join(ckpt_dir, "best_online.pth"))

        if mini_infer_stats["mean_iou"] > best_mini_infer_mean_iou:
            best_mini_infer_mean_iou = mini_infer_stats["mean_iou"]
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, os.path.join(ckpt_dir, "best_mini_infer.pth"))

    print("\nTraining completed.")
    print(f"Best batch validation IoU: {best_val_iou:.4f}")
    print(f"Best online validation Mean IoU: {best_online_mean_iou:.4f}")
    print(f"Best mini infer Mean IoU: {best_mini_infer_mean_iou:.4f}")


if __name__ == "__main__":
    main() """

# ver2 | 학습 후반에 GT 도움을 끊고, 실제 infer처럼 버티는 능력을 학습시키는 것에 더 집중하는 방식으로 수정.
# GT 도움을 끊는 시점을 epoch 20%로 고정하고, 이후에는 GT 도움 없이도 모델이 버티도록 학습시키는 방식.
# 또한, GT 도움을 끊은 이후에는 모델이 예측한 박스를 기반으로 다음 프레임을 처리하도록 변경. 이를 통해 모델이 실제 추적 상황에서의 어려움을 더 잘 학습할 수 있도록 함.
from __future__ import annotations

import argparse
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
from tools.tracking_step import (
    ensure_pil_rgb,
    preprocess_crop_to_model_tensor,
    sample_target,
    tracking_step,
    box_xywh_to_image_cxcywh_norm,
    get_tracking_policy_params,
    xywh_to_xyxy_np,
)
from utils.bbox_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy, matched_box_iou
from utils.misc import (
    AverageMeter,
    compute_eta,
    ensure_dir,
    format_time,
    get_device,
    set_seed,
)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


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


def list_image_files(seq_dir: str) -> List[str]:
    files = []
    for name in sorted(os.listdir(seq_dir)):
        if name.lower().endswith(IMG_EXTS):
            files.append(os.path.join(seq_dir, name))
    return files


def list_sequence_dirs(split_dir: str) -> List[str]:
    return sorted(
        [
            d for d in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, d))
        ]
    )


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


def compute_iou_xywh_np(box1: np.ndarray, box2: np.ndarray) -> float:
    b1 = torch.tensor(box1, dtype=torch.float32).unsqueeze(0)
    b2 = torch.tensor(box2, dtype=torch.float32).unsqueeze(0)
    iou = matched_box_iou(box_xywh_to_xyxy(b1), box_xywh_to_xyxy(b2))[0].item()
    return float(iou)


def compute_batch_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
    target_xyxy = box_cxcywh_to_xyxy(target_boxes)
    return matched_box_iou(pred_xyxy, target_xyxy).clamp(0.0, 1.0)


def build_quality_targets(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        iou = compute_batch_iou(pred_boxes.detach(), target_boxes.detach())
        valid = valid_mask.float().view(-1)
        quality = (iou * valid).unsqueeze(-1)
    return quality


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

        # --------------------------------------------------
        # 1) image-space IoU penalty (가장 강하게)
        # --------------------------------------------------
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

        # --------------------------------------------------
        # 2) center shift penalty
        # --------------------------------------------------
        shift_ratio = center_shift / max(allowed_shift, 1e-6)
        if shift_ratio > 1.00:
            penalty *= 0.05
        elif shift_ratio > 0.90:
            penalty *= 0.15
        elif shift_ratio > 0.80:
            penalty *= 0.35
        elif shift_ratio > 0.65:
            penalty *= 0.65

        # --------------------------------------------------
        # 3) scale change penalty
        # --------------------------------------------------
        scale_ratio = scale_change / max(max_scale_change, 1e-6)
        if scale_ratio > 1.00:
            penalty *= 0.05
        elif scale_ratio > 0.90:
            penalty *= 0.15
        elif scale_ratio > 0.80:
            penalty *= 0.35
        elif scale_ratio > 0.65:
            penalty *= 0.70

        # --------------------------------------------------
        # 4) edge sticky penalty
        # --------------------------------------------------
        if edge_name != "":
            penalty *= 0.35

        # --------------------------------------------------
        # 5) very bad geometry 추가 억제
        # --------------------------------------------------
        if raw_iou_image < 0.20 and shift_ratio > 0.90:
            penalty *= 0.10

        if raw_iou_image < 0.20 and scale_ratio > 0.90:
            penalty *= 0.10

        # numerical safety
        penalty = float(np.clip(penalty, 0.0, 1.0))

        quality = (iou_crop * valid * penalty).unsqueeze(-1)
        quality = quality.clamp(0.0, 1.0)

        return quality, float(raw_iou_image), float(penalty)


def build_recovery_quality_targets(
    recovery_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
    base_target_scores: torch.Tensor,
    reject_like: bool,
    suspicious_like: bool,
) -> torch.Tensor:
    """
    Recovery head target quality

    목표:
    - recovery 상황에서는 main head보다 조금 더 적극적으로 GT 쪽으로 끌어당김
    - 하지만 IoU가 낮은 recovery candidate에 높은 score를 주지는 않음
    """
    with torch.no_grad():
        iou_recovery = compute_batch_iou(recovery_boxes.detach(), target_boxes.detach())
        valid = valid_mask.float().view(-1)

        target = (iou_recovery * valid).unsqueeze(-1)

        # --------------------------------------------------
        # 기본적으로는 recovery IoU 기반
        # --------------------------------------------------

        # reject/suspicious 상황에서는 recovery head를 더 적극적으로 쓰도록
        # base target보다 조금 높게 보정하되, 과도하게 높이지 않음
        if reject_like:
            boosted = torch.maximum(target, base_target_scores * 1.15)
        elif suspicious_like:
            boosted = torch.maximum(target, base_target_scores * 1.08)
        else:
            boosted = torch.maximum(target, base_target_scores)

        # --------------------------------------------------
        # 하지만 recovery IoU가 너무 낮으면 강하게 제한
        # --------------------------------------------------
        low_mask_1 = (iou_recovery < 0.10).unsqueeze(-1)
        low_mask_2 = ((iou_recovery >= 0.10) & (iou_recovery < 0.20)).unsqueeze(-1)
        low_mask_3 = ((iou_recovery >= 0.20) & (iou_recovery < 0.35)).unsqueeze(-1)

        boosted = torch.where(low_mask_1, boosted * 0.05, boosted)
        boosted = torch.where(low_mask_2, boosted * 0.20, boosted)
        boosted = torch.where(low_mask_3, boosted * 0.50, boosted)

        # valid mask 적용
        boosted = boosted * valid.unsqueeze(-1)

        return boosted.clamp(0.0, 1.0)


def compute_temporal_smoothness_loss(
    pred_box_seq: torch.Tensor,
    valid_seq: Optional[torch.Tensor],
    center_weight: float = 1.0,
    size_weight: float = 0.25,
) -> torch.Tensor:
    if pred_box_seq.size(1) <= 1:
        return pred_box_seq.new_zeros(())

    centers = pred_box_seq[..., :2]
    sizes = pred_box_seq[..., 2:]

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


def get_teacher_force_prob_for_epoch(cfg, epoch: int) -> float:
    if not bool(getattr(cfg.train, "use_teacher_force_schedule", True)):
        return float(getattr(cfg.train, "teacher_force_prob", 0.2))

    p_start = float(getattr(cfg.train, "teacher_force_prob_start", 0.30))
    p_mid = float(getattr(cfg.train, "teacher_force_prob_mid", 0.10))
    p_end = float(getattr(cfg.train, "teacher_force_prob_end", 0.00))
    mid_epoch = int(getattr(cfg.train, "teacher_force_mid_epoch", 20))
    end_epoch = int(getattr(cfg.train, "teacher_force_end_epoch", 35))

    if epoch <= mid_epoch:
        return p_start
    if epoch <= end_epoch:
        return p_mid
    return p_end


def build_temporal_weights(seq_len: int, cfg, device: torch.device) -> torch.Tensor:
    raw = tuple(getattr(cfg.train, "temporal_loss_weights", (0.10, 0.15, 0.20, 0.25, 0.30)))
    if len(raw) == seq_len:
        w = torch.tensor(raw, device=device, dtype=torch.float32)
        return w / w.sum().clamp_min(1e-6)
    w = torch.ones(seq_len, device=device, dtype=torch.float32)
    return w / w.sum().clamp_min(1e-6)


def stabilize_state_list(h_prev_list, cfg):
    if h_prev_list is None:
        return None
    if not bool(getattr(cfg.train, "use_state_stability", True)):
        return h_prev_list

    clip_value = float(getattr(cfg.train, "state_clip_value", 10.0))
    norm_clip_value = float(getattr(cfg.train, "state_norm_clip_value", 200.0))
    eps = float(getattr(cfg.train, "state_stability_eps", 1e-6))

    def _stabilize(x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x, min=-clip_value, max=clip_value)
        flat = x.flatten(start_dim=1)
        norms = torch.norm(flat, dim=1, keepdim=True).clamp_min(eps)
        scale = torch.clamp(norm_clip_value / norms, max=1.0)
        return (flat * scale).view_as(x)

    if isinstance(h_prev_list, (list, tuple)):
        out = []
        for x in h_prev_list:
            if torch.is_tensor(x):
                if not torch.isfinite(x).all():
                    return None
                out.append(_stabilize(x))
            else:
                out.append(x)
        return out

    if torch.is_tensor(h_prev_list):
        if not torch.isfinite(h_prev_list).all():
            return None
        return _stabilize(h_prev_list)

    return h_prev_list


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


def maybe_reset_state_list(h_prev_list, cfg):
    if h_prev_list is None:
        return None
    thr = float(getattr(cfg.train, "state_reset_threshold", 1000.0))
    if compute_state_norm(h_prev_list) > thr:
        return None
    return h_prev_list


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
    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)
    final_aux_weight = float(getattr(cfg.train, "final_box_aux_weight", 0.5))
    teacher_force_prob = get_teacher_force_prob_for_epoch(cfg, epoch)
    max_templates = int(cfg.data.num_templates)
    keep_initial_template = bool(getattr(cfg.train, "keep_initial_template", True))
    params = get_tracking_policy_params(cfg)

    template_memory = template_tensor_to_memory_list(template.detach().cpu())
    current_box_xywh = init_box_xywh.detach().cpu().numpy().astype(np.float32)
    last_good_box_xywh = current_box_xywh.copy()
    h_prev_list = None

    seq_weights = build_temporal_weights(len(search_image_paths), cfg, device=device)

    step_losses, step_cls, step_l1, step_giou = [], [], [], []
    step_recovery_cls, step_recovery_iou = [], []
    step_ious, step_scores, step_score_targets, step_final_aux = [], [], [], []
    step_alphas, step_final_confs = [], []
    pred_box_seq = []

    final_outputs = None
    final_target_boxes = None
    final_search_tensor_for_vis = None
    last_step_result = None

    reject_streak = 0
    accept_streak = 0

    for t, img_path in enumerate(search_image_paths):
        h_prev_list = stabilize_state_list(maybe_reset_state_list(h_prev_list, cfg), cfg)

        img = ensure_pil_rgb(Image.open(img_path).convert("RGB"))
        img_w, img_h = img.size
        gt_box_xywh = gt_box_seq[t].detach().cpu().numpy().astype(np.float32)

        template_input_t = template_memory_to_input(template_memory).to(device)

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

        pred_score = step_result.pred_score

        target_box_norm_np = build_target_box_norm_in_crop(gt_box_xywh, step_result.crop_info)
        target_boxes_t = torch.from_numpy(target_box_norm_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        valid_mask_t = valid_seq[t].view(1, -1).to(device)

        target_scores_t, raw_iou_img, score_penalty = build_quality_targets_advanced(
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

        reject_like = bool(step_result.hard_reject)
        suspicious_like = bool(step_result.suspicious)

        recovery_target_scores_t = None
        if recovery_boxes_t is not None and recovery_scores_t is not None:
            recovery_target_scores_t = build_recovery_quality_targets(
                recovery_boxes=recovery_boxes_t,
                target_boxes=target_boxes_t,
                valid_mask=valid_mask_t,
                base_target_scores=target_scores_t,
                reject_like=reject_like,
                suspicious_like=suspicious_like,
            )

        raw_loss_t, loss_dict_t = criterion(
            pred_boxes=pred_boxes_t,
            pred_scores=pred_scores_t,
            target_boxes=target_boxes_t,
            target_scores=target_scores_t,
            recovery_boxes=recovery_boxes_t,
            recovery_scores=recovery_scores_t,
            recovery_target_boxes=target_boxes_t,
            recovery_target_scores=recovery_target_scores_t,
            return_aux=True,
        )

        aux_final_loss_t = final_box_aux_loss(
            final_box_xywh=step_result.final_box_xywh,
            gt_box_xywh=gt_box_xywh,
            img_w=img_w,
            img_h=img_h,
            device=device,
        )

        total_loss_t = raw_loss_t + final_aux_weight * aux_final_loss_t
        if not torch.isfinite(total_loss_t):
            return None, None, None, None, {"skip_batch": True, "skip_reason": "nonfinite_loss"}

        step_losses.append(total_loss_t)
        step_cls.append(loss_dict_t["loss_cls"])
        step_l1.append(loss_dict_t["loss_l1"])
        step_giou.append(loss_dict_t["loss_giou"])
        step_recovery_cls.append(loss_dict_t.get("recovery_loss_cls", pred_boxes_t.new_zeros(())))
        step_recovery_iou.append(loss_dict_t.get("recovery_box_iou_mean", pred_boxes_t.new_zeros(())))
        step_final_aux.append(aux_final_loss_t)
        step_alphas.append(torch.tensor(step_result.update_alpha, device=device))
        step_final_confs.append(torch.tensor(step_result.final_confidence, device=device))

        with torch.no_grad():
            step_ious.append(compute_batch_iou(pred_boxes_t.detach(), target_boxes_t.detach()).mean())
            step_scores.append(pred_scores_t.detach().sigmoid().mean())
            step_score_targets.append(target_scores_t.detach().mean())

        pred_box_seq.append(pred_boxes_t)
        current_box_xywh = step_result.final_box_xywh.copy()
        last_good_box_xywh = step_result.last_good_box_xywh_next.copy()
        h_prev_list = step_result.h_prev_list_next
        reject_streak = step_result.reject_streak_next
        accept_streak = step_result.accept_streak_next

        if (
            pred_score >= params.template_update_score_threshold
            and reject_streak == 0
            and (not step_result.suspicious)
            and params.template_update_interval > 0
            and ((t + 1) % params.template_update_interval == 0)
        ):
            use_teacher_force_box = is_train and (random.random() < teacher_force_prob)
            template_box_xywh = gt_box_xywh.copy() if use_teacher_force_box else last_good_box_xywh.copy()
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

        final_outputs = outputs
        final_target_boxes = target_boxes_t
        final_search_tensor_for_vis = step_result.search_tensor
        last_step_result = step_result

    weighted_loss = torch.stack(step_losses) * seq_weights
    total_loss = weighted_loss.sum()

    agg_loss_dict = {
        "loss_cls": (torch.stack(step_cls) * seq_weights).sum(),
        "loss_l1": (torch.stack(step_l1) * seq_weights).sum(),
        "loss_giou": (torch.stack(step_giou) * seq_weights).sum(),
        "loss_final_aux": (torch.stack(step_final_aux) * seq_weights).sum(),
        "recovery_loss_cls": (torch.stack(step_recovery_cls) * seq_weights).sum(),
        "recovery_box_iou_mean": (torch.stack(step_recovery_iou) * seq_weights).sum(),
    }

    temporal_loss = torch.tensor(0.0, device=device)
    if bool(getattr(cfg.train, "use_temporal_loss", True)) and len(pred_box_seq) > 1:
        pred_box_seq_t = torch.stack(pred_box_seq, dim=1)
        temporal_loss = compute_temporal_smoothness_loss(
            pred_box_seq=pred_box_seq_t,
            valid_seq=valid_seq.unsqueeze(0).to(device),
            center_weight=float(getattr(cfg.train, "temporal_center_weight", 1.0)),
            size_weight=float(getattr(cfg.train, "temporal_size_weight", 0.25)),
        )
        total_loss = total_loss + float(getattr(cfg.train, "temporal_loss_weight", 0.3)) * temporal_loss

    stats = {
        "iou": float((torch.stack(step_ious) * seq_weights).sum().item()),
        "score": float((torch.stack(step_scores) * seq_weights).sum().item()),
        "score_tgt": float((torch.stack(step_score_targets) * seq_weights).sum().item()),
        "alpha": float((torch.stack(step_alphas) * seq_weights).sum().item()),
        "final_confidence": float((torch.stack(step_final_confs) * seq_weights).sum().item()),
        "recovery_cls": float(agg_loss_dict["recovery_loss_cls"].item()),
        "recovery_iou": float(agg_loss_dict["recovery_box_iou_mean"].item()),
        "seq_len": len(search_image_paths),
        "state_norm": 0.0 if h_prev_list is None else 1.0,
        "teacher_force_prob": float(teacher_force_prob),
        "temporal_loss": float(temporal_loss.item()),
        "final_search_tensor_for_vis": final_search_tensor_for_vis,
        "last_step_result": last_step_result,
        "skip_batch": False,
    }

    return total_loss, agg_loss_dict, final_outputs, final_target_boxes, stats


def parse_temporal_batch(batch: Dict[str, Any]):
    return (
        batch["template"],
        batch["init_box_xywh"].float(),
        batch["search_gt_bbox_xywh_seq"].float(),
        batch["valid_seq"].float(),
        batch["search_image_paths_str"],
    )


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

    first_img = ensure_pil_rgb(Image.open(image_paths[0]).convert("RGB"))
    first_box = gt_boxes[0].copy()

    template_crop, _ = sample_target(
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
        img = ensure_pil_rgb(Image.open(image_paths[idx]).convert("RGB"))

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
        last_good_box_xywh = step_result.last_good_box_xywh_next.copy()
        h_prev_list = step_result.h_prev_list_next
        reject_streak = step_result.reject_streak_next
        accept_streak = step_result.accept_streak_next

        pred_boxes.append(current_box_xywh.copy())
        frame_scores.append(float(step_result.pred_score))
        frame_final_confs.append(float(step_result.final_confidence))
        reject_flags.append(1 if step_result.hard_reject or step_result.suspicious else 0)
        reasons.append(step_result.reason)

        if (
            step_result.pred_score >= params.template_update_score_threshold
            and reject_streak == 0
            and (not step_result.suspicious)
            and params.template_update_interval > 0
            and (idx % params.template_update_interval) == 0
        ):
            new_template_crop, _ = sample_target(
                img,
                last_good_box_xywh,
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
                score_raw=float(step_result.pred_score),
                final_conf=float(step_result.final_confidence),
                save_path=os.path.join(save_dir, f"{idx+1:08d}.jpg"),
                update_alpha=float(step_result.update_alpha),
                reason=step_result.reason,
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
def evaluate_full_sequence(
    model,
    cfg,
    device: torch.device,
    seq_dir: str,
):
    return run_fixed_mini_infer(
        model=model,
        cfg=cfg,
        device=device,
        seq_dir=seq_dir,
        save_dir=None,
        max_frames=None,
    )


def run_batch_rollout(model, criterion, batch, cfg, device, epoch: int, is_train: bool):
    template_batch, init_box_batch, gt_seq_batch, valid_seq_batch, paths_blob_batch = parse_temporal_batch(batch)
    batch_size = template_batch.shape[0]

    loss_list, cls_list, l1_list, giou_list = [], [], [], []
    recovery_cls_list, recovery_iou_list = [], []
    iou_list, score_list, score_tgt_list = [], [], []
    alpha_list, final_conf_list = [], []
    seq_len_list, temp_loss_list, tf_prob_list = [], [], []

    final_outputs_any = None
    final_target_any = None
    final_search_tensor_any = None
    skipped = 0

    for b in range(batch_size):
        paths_b = split_paths(paths_blob_batch[b])
        loss_b, loss_dict_b, final_outputs_b, final_target_b, stats_b = run_one_sequence_rollout(
            model=model,
            criterion=criterion,
            template=template_batch[b],
            init_box_xywh=init_box_batch[b],
            search_image_paths=paths_b,
            gt_box_seq=gt_seq_batch[b],
            valid_seq=valid_seq_batch[b],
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
        iou_list.append(torch.tensor(stats_b["iou"], device=device))
        score_list.append(torch.tensor(stats_b["score"], device=device))
        score_tgt_list.append(torch.tensor(stats_b["score_tgt"], device=device))
        alpha_list.append(torch.tensor(stats_b["alpha"], device=device))
        final_conf_list.append(torch.tensor(stats_b["final_confidence"], device=device))
        seq_len_list.append(torch.tensor(float(stats_b["seq_len"]), device=device))
        temp_loss_list.append(torch.tensor(stats_b["temporal_loss"], device=device))
        tf_prob_list.append(torch.tensor(stats_b["teacher_force_prob"], device=device))

        final_outputs_any = final_outputs_b
        final_target_any = final_target_b
        final_search_tensor_any = stats_b.get("final_search_tensor_for_vis", None)

    if len(loss_list) == 0:
        return None, None, None, None, {"skip_batch": True, "skip_reason": "all_samples_skipped"}, None

    out_loss = torch.stack(loss_list).mean()
    out_dict = {
        "loss_cls": torch.stack(cls_list).mean(),
        "loss_l1": torch.stack(l1_list).mean(),
        "loss_giou": torch.stack(giou_list).mean(),
        "recovery_loss_cls": torch.stack(recovery_cls_list).mean(),
        "recovery_box_iou_mean": torch.stack(recovery_iou_list).mean(),
    }
    stats = {
        "iou": float(torch.stack(iou_list).mean().item()),
        "score": float(torch.stack(score_list).mean().item()),
        "score_tgt": float(torch.stack(score_tgt_list).mean().item()),
        "alpha": float(torch.stack(alpha_list).mean().item()),
        "final_confidence": float(torch.stack(final_conf_list).mean().item()),
        "recovery_cls": float(torch.stack(recovery_cls_list).mean().item()),
        "recovery_iou": float(torch.stack(recovery_iou_list).mean().item()),
        "seq_len": float(torch.stack(seq_len_list).mean().item()),
        "state_norm": 0.0,
        "teacher_force_prob": float(torch.stack(tf_prob_list).mean().item()),
        "temporal_loss": float(torch.stack(temp_loss_list).mean().item()),
        "skip_batch": False,
        "skipped_samples": skipped,
    }
    return out_loss, out_dict, final_outputs_any, final_target_any, stats, final_search_tensor_any


@torch.no_grad()
def run_mid_batch_mini_infer(
    model,
    cfg,
    device: torch.device,
    fixed_seq_dir: Optional[str],
    batch_idx: int,
    epoch: int,
    mini_infer_dir: str,
):
    if fixed_seq_dir is None:
        return None

    save_vis = bool(getattr(cfg.train, "mini_infer_visualize", False))
    save_dir = None
    if save_vis:
        save_dir = os.path.join(mini_infer_dir, f"epoch_{epoch:03d}_batch_{batch_idx:04d}")

    return run_fixed_mini_infer(
        model=model,
        cfg=cfg,
        device=device,
        seq_dir=fixed_seq_dir,
        save_dir=save_dir,
        max_frames=None,
    )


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
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_target_meter = AverageMeter("score_tgt")
    alpha_meter = AverageMeter("alpha")
    final_conf_meter = AverageMeter("final_conf")
    seq_len_meter = AverageMeter("seq_len")
    temp_loss_meter = AverageMeter("temp_loss")
    tf_prob_meter = AverageMeter("tf_prob")

    num_batches = len(loader)
    skipped_batches = 0
    mini_infer_interval = int(getattr(cfg.train, "mini_infer_batch_interval", 200))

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

        pred_boxes = final_outputs["pred_boxes"]
        pred_scores = final_outputs["pred_scores"]

        loss_meter.update(loss.item(), 1)
        cls_meter.update(loss_dict["loss_cls"].item(), 1)
        l1_meter.update(loss_dict["loss_l1"].item(), 1)
        giou_meter.update(loss_dict["loss_giou"].item(), 1)
        recovery_cls_meter.update(loss_dict.get("recovery_loss_cls", torch.tensor(0.0)).item(), 1)
        recovery_iou_meter.update(loss_dict.get("recovery_box_iou_mean", torch.tensor(0.0)).item(), 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_target_meter.update(stats["score_tgt"], 1)
        alpha_meter.update(stats["alpha"], 1)
        final_conf_meter.update(stats["final_confidence"], 1)
        seq_len_meter.update(stats["seq_len"], 1)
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
            f"RecoveryCls {recovery_cls_meter.avg:.4f} | "
            f"RecoveryIoU {recovery_iou_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_target_meter.avg:.4f} | "
            f"Alpha {alpha_meter.avg:.4f} | "
            f"FinalConf {final_conf_meter.avg:.4f} | "
            f"Temp {temp_loss_meter.avg:.4f} | "
            f"TFProb {tf_prob_meter.avg:.3f} | "
            f"SeqLen {seq_len_meter.avg:.2f} | "
            f"Skipped {skipped_batches} | "
            f"LR {lr_now:.6e} | ETA {epoch_eta}"
        )

        if batch_idx == 1 and final_outputs is not None and final_target_boxes is not None and final_search_tensor is not None:
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"train_epoch_{epoch:03d}.jpg")
            title = (
                f"Train E{epoch:03d} "
                f"IoU={stats['iou']:.3f} "
                f"ScoreRaw={pred_scores.detach().sigmoid().mean().item():.3f} "
                f"Alpha={stats['alpha']:.3f} "
                f"FinalConf={stats['final_confidence']:.3f}"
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

        if fixed_seq_dir is not None and mini_infer_interval > 0 and (batch_idx % mini_infer_interval == 0):
            model.eval()
            mid_stats = run_mid_batch_mini_infer(
                model=model,
                cfg=cfg,
                device=device,
                fixed_seq_dir=fixed_seq_dir,
                batch_idx=batch_idx,
                epoch=epoch,
                mini_infer_dir=mini_infer_dir,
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
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "alpha": alpha_meter.avg,
        "final_confidence": final_conf_meter.avg,
        "seq_len": seq_len_meter.avg,
        "state_norm": 0.0,
        "temporal_loss": temp_loss_meter.avg,
        "teacher_force_prob": tf_prob_meter.avg,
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
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_target_meter = AverageMeter("score_tgt")
    alpha_meter = AverageMeter("alpha")
    final_conf_meter = AverageMeter("final_conf")
    seq_len_meter = AverageMeter("seq_len")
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
            continue
        if loss is None or (not torch.isfinite(loss)):
            skipped_batches += 1
            continue

        pred_boxes = final_outputs["pred_boxes"]
        pred_scores = final_outputs["pred_scores"]

        loss_meter.update(loss.item(), 1)
        cls_meter.update(loss_dict["loss_cls"].item(), 1)
        l1_meter.update(loss_dict["loss_l1"].item(), 1)
        giou_meter.update(loss_dict["loss_giou"].item(), 1)
        recovery_cls_meter.update(loss_dict.get("recovery_loss_cls", torch.tensor(0.0)).item(), 1)
        recovery_iou_meter.update(loss_dict.get("recovery_box_iou_mean", torch.tensor(0.0)).item(), 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_target_meter.update(stats["score_tgt"], 1)
        alpha_meter.update(stats["alpha"], 1)
        final_conf_meter.update(stats["final_confidence"], 1)
        seq_len_meter.update(stats["seq_len"], 1)
        temp_loss_meter.update(stats["temporal_loss"], 1)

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
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_target_meter.avg:.4f} | "
            f"Alpha {alpha_meter.avg:.4f} | "
            f"FinalConf {final_conf_meter.avg:.4f} | "
            f"Temp {temp_loss_meter.avg:.4f} | "
            f"SeqLen {seq_len_meter.avg:.2f} | "
            f"Skipped {skipped_batches} | ETA {eta}"
        )

        if batch_idx == 1 and final_outputs is not None and final_target_boxes is not None and final_search_tensor is not None:
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"val_epoch_{epoch:03d}.jpg")
            title = (
                f"Val E{epoch:03d} "
                f"IoU={stats['iou']:.3f} "
                f"ScoreRaw={pred_scores.detach().sigmoid().mean().item():.3f} "
                f"Alpha={stats['alpha']:.3f} "
                f"FinalConf={stats['final_confidence']:.3f}"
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
        "recovery_cls": recovery_cls_meter.avg,
        "recovery_iou": recovery_iou_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "alpha": alpha_meter.avg,
        "final_confidence": final_conf_meter.avg,
        "seq_len": seq_len_meter.avg,
        "state_norm": 0.0,
        "temporal_loss": temp_loss_meter.avg,
        "skipped_batches": skipped_batches,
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
        stats = evaluate_full_sequence(
            model=model,
            cfg=cfg,
            device=device,
            seq_dir=seq_dir,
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


def save_history_json(history: Dict[str, List[float]], save_path: str) -> None:
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def save_training_curves(history: Dict[str, List[float]], save_dir: str) -> None:
    ensure_dir(save_dir)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    def _save_curve(y1, y2, title, ylabel, fname, label1, label2):
        if len(y1) == 0 or len(y2) == 0:
            return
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
    _save_curve(history["train_score"], history["val_score"], "Training / Validation ScoreRaw", "ScoreRaw", "score_curve.png", "train_score", "val_score")
    _save_curve(history["train_final_confidence"], history["val_final_confidence"], "Training / Validation Final Confidence", "Final Confidence", "final_conf_curve.png", "train_final_conf", "val_final_conf")
    _save_curve(history["online_val_mean_iou"], history["mini_infer_mean_iou"], "Online Val / Mini Infer Mean IoU", "Mean IoU", "tracking_quality_curve.png", "online_val_mean_iou", "mini_infer_mean_iou")

    if len(history["online_val_drift_rate"]) > 0 and len(history["mini_infer_rejects"]) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history["online_val_drift_rate"], label="online_val_drift_rate")
        plt.plot(epochs, history["mini_infer_rejects"], label="mini_infer_rejects")
        plt.xlabel("Epoch")
        plt.ylabel("Value")
        plt.title("Drift / Reject Trend")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "drift_reject_curve.png"))
        plt.close()


def init_empty_history() -> Dict[str, List[float]]:
    return {
        "train_loss": [],
        "train_iou": [],
        "train_score": [],
        "train_alpha": [],
        "train_final_confidence": [],
        "train_recovery_cls": [],
        "train_recovery_iou": [],
        "train_state_norm": [],
        "val_loss": [],
        "val_iou": [],
        "val_score": [],
        "val_alpha": [],
        "val_final_confidence": [],
        "val_recovery_cls": [],
        "val_recovery_iou": [],
        "val_state_norm": [],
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


def merge_history(base_history: Dict[str, List[float]], loaded_history: Optional[Dict[str, List[float]]]) -> Dict[str, List[float]]:
    if loaded_history is None:
        return base_history
    for k in base_history.keys():
        if k in loaded_history and isinstance(loaded_history[k], list):
            base_history[k] = loaded_history[k]
    return base_history


def infer_best_metrics_from_history(history: Dict[str, List[float]]) -> Tuple[float, float, float]:
    best_val_iou = max(history.get("val_iou", [-1.0])) if len(history.get("val_iou", [])) > 0 else -1.0
    best_online_mean_iou = (
        max(history.get("online_val_mean_iou", [-1.0]))
        if len(history.get("online_val_mean_iou", [])) > 0
        else -1.0
    )
    best_mini_infer_mean_iou = (
        max(history.get("mini_infer_mean_iou", [-1.0]))
        if len(history.get("mini_infer_mean_iou", [])) > 0
        else -1.0
    )
    return best_val_iou, best_online_mean_iou, best_mini_infer_mean_iou


def try_resume(
    model,
    optimizer,
    scheduler,
    scaler,
    history: Dict[str, List[float]],
    exp_dir: str,
    ckpt_dir: str,
    resume_path: str,
    no_resume: bool,
):
    if no_resume:
        print("[Resume] disabled by --no_resume")
        return 1, history, -1.0, -1.0, -1.0

    final_resume_path = resume_path.strip()
    if final_resume_path == "":
        final_resume_path = os.path.join(ckpt_dir, "latest.pth")

    if not os.path.isfile(final_resume_path):
        print(f"[Resume] checkpoint not found, start fresh: {final_resume_path}")
        return 1, history, -1.0, -1.0, -1.0

    print(f"[Resume] loading: {final_resume_path}")
    ckpt = torch.load(final_resume_path, map_location="cpu")

    if "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
    else:
        model.load_state_dict(ckpt, strict=True)
        print("[Resume] model-only checkpoint detected")
        return 1, history, -1.0, -1.0, -1.0

    if "optimizer" in ckpt and ckpt["optimizer"] is not None:
        optimizer.load_state_dict(ckpt["optimizer"])

    if "scheduler" in ckpt and ckpt["scheduler"] is not None and scheduler is not None:
        try:
            scheduler.load_state_dict(ckpt["scheduler"])
        except Exception as e:
            print(f"[Resume] scheduler load skipped: {e}")

    if "scaler" in ckpt and ckpt["scaler"] is not None and scaler is not None:
        try:
            scaler.load_state_dict(ckpt["scaler"])
        except Exception as e:
            print(f"[Resume] scaler load skipped: {e}")

    loaded_history = ckpt.get("history", None)

    history_json_path = os.path.join(exp_dir, "history.json")
    if loaded_history is None and os.path.isfile(history_json_path):
        try:
            with open(history_json_path, "r", encoding="utf-8") as f:
                loaded_history = json.load(f)
            print(f"[Resume] history loaded from json: {history_json_path}")
        except Exception as e:
            print(f"[Resume] history json load skipped: {e}")

    history = merge_history(history, loaded_history)
    best_val_iou, best_online_mean_iou, best_mini_infer_mean_iou = infer_best_metrics_from_history(history)

    last_epoch = int(ckpt.get("epoch", 0))
    start_epoch = last_epoch + 1

    print(
        f"[Resume] loaded_epoch={last_epoch} | "
        f"next_epoch={start_epoch} | "
        f"best_val_iou={best_val_iou:.4f} | "
        f"best_online_mean_iou={best_online_mean_iou:.4f} | "
        f"best_mini_infer_mean_iou={best_mini_infer_mean_iou:.4f}"
    )

    return start_epoch, history, best_val_iou, best_online_mean_iou, best_mini_infer_mean_iou


def main():
    args = parse_args()
    cfg = get_config()
    set_seed(cfg.train.seed)

    device = get_device()
    print(f"[Device] {device}")

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    vis_dir = os.path.join(exp_dir, "visualizations")
    curve_dir = os.path.join(exp_dir, "curves")
    mini_infer_dir = os.path.join(exp_dir, "mini_infer")

    ensure_dir(exp_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)
    ensure_dir(curve_dir)
    ensure_dir(mini_infer_dir)

    train_dataset = GOT10KTrackingDataset(cfg=cfg, split="train", transform=None, normalize=True)
    val_dataset = GOT10KTrackingDataset(cfg=cfg, split="val", transform=None, normalize=True)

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

    start_epoch, history, best_val_iou, best_online_mean_iou, best_mini_infer_mean_iou = try_resume(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        history=history,
        exp_dir=exp_dir,
        ckpt_dir=ckpt_dir,
        resume_path=args.resume,
        no_resume=args.no_resume,
    )

    global_start_time = time.time()

    if start_epoch > cfg.train.epochs:
        print(f"[Done] start_epoch ({start_epoch}) > total epochs ({cfg.train.epochs}). Nothing to train.")
        return

    for epoch in range(start_epoch, cfg.train.epochs + 1):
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
            epoch_start_time=epoch_start,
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
            mini_seq_save_dir = os.path.join(mini_infer_dir, f"epoch_{epoch:03d}")
            mini_infer_stats = run_fixed_mini_infer(
                model=model,
                cfg=cfg,
                device=device,
                seq_dir=fixed_seq_dir,
                save_dir=mini_seq_save_dir if bool(getattr(cfg.train, "mini_infer_visualize", False)) else None,
                max_frames=None,
            ) or mini_infer_stats

        scheduler.step()

        epoch_time = time.time() - epoch_start
        total_elapsed = time.time() - global_start_time
        remaining = (total_elapsed / max(epoch - start_epoch + 1, 1)) * (cfg.train.epochs - epoch)

        history["train_loss"].append(train_stats["loss"])
        history["train_iou"].append(train_stats["iou"])
        history["train_score"].append(train_stats["score"])
        history["train_alpha"].append(train_stats["alpha"])
        history["train_final_confidence"].append(train_stats["final_confidence"])
        history["train_recovery_cls"].append(train_stats["recovery_cls"])
        history["train_recovery_iou"].append(train_stats["recovery_iou"])
        history["train_state_norm"].append(train_stats["state_norm"])

        history["val_loss"].append(val_stats["loss"])
        history["val_iou"].append(val_stats["iou"])
        history["val_score"].append(val_stats["score"])
        history["val_alpha"].append(val_stats["alpha"])
        history["val_final_confidence"].append(val_stats["final_confidence"])
        history["val_recovery_cls"].append(val_stats["recovery_cls"])
        history["val_recovery_iou"].append(val_stats["recovery_iou"])
        history["val_state_norm"].append(val_stats["state_norm"])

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
            f"IoU {train_stats['iou']:.4f} | "
            f"ScoreRaw {train_stats['score']:.4f} | "
            f"Alpha {train_stats['alpha']:.4f} | "
            f"FinalConf {train_stats['final_confidence']:.4f} | "
            f"RecoveryCls {train_stats['recovery_cls']:.4f} | "
            f"RecoveryIoU {train_stats['recovery_iou']:.4f} | "
            f"TFProb {train_stats['teacher_force_prob']:.3f}"
        )
        print(
            f"[Valid] Loss {val_stats['loss']:.4f} | "
            f"IoU {val_stats['iou']:.4f} | "
            f"ScoreRaw {val_stats['score']:.4f} | "
            f"Alpha {val_stats['alpha']:.4f} | "
            f"FinalConf {val_stats['final_confidence']:.4f} | "
            f"RecoveryCls {val_stats['recovery_cls']:.4f} | "
            f"RecoveryIoU {val_stats['recovery_iou']:.4f}"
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

        latest_path = os.path.join(ckpt_dir, "latest.pth")
        save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, latest_path)

        epoch_path = os.path.join(
            ckpt_dir,
            f"epoch_{epoch:03d}_valIoU_{val_stats['iou']:.4f}_valLoss_{val_stats['loss']:.4f}.pth",
        )
        save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, epoch_path)

        if val_stats["iou"] > best_val_iou:
            best_val_iou = val_stats["iou"]
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, os.path.join(ckpt_dir, "best.pth"))
            print(f"[Best Updated] epoch={epoch:03d} | val_iou={best_val_iou:.4f}")

        if online_val_stats["mean_iou"] > best_online_mean_iou:
            best_online_mean_iou = online_val_stats["mean_iou"]
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, os.path.join(ckpt_dir, "best_online.pth"))
            print(f"[Best Online Updated] epoch={epoch:03d} | online_mean_iou={best_online_mean_iou:.4f}")

        if mini_infer_stats["mean_iou"] > best_mini_infer_mean_iou:
            best_mini_infer_mean_iou = mini_infer_stats["mean_iou"]
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, history, os.path.join(ckpt_dir, "best_mini_infer.pth"))
            print(f"[Best MiniInfer Updated] epoch={epoch:03d} | mini_infer_mean_iou={best_mini_infer_mean_iou:.4f}")

    print("\nTraining completed.")
    print(f"Best batch validation IoU: {best_val_iou:.4f}")
    print(f"Best online validation Mean IoU: {best_online_mean_iou:.4f}")
    print(f"Best mini infer Mean IoU: {best_mini_infer_mean_iou:.4f}")


if __name__ == "__main__":
    main()