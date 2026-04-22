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
from datasets.tracking_dataset import GOT10KTrackingDataset, build_default_bbox_pair_transform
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

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# =========================================================
# Basic utils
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
        if valid_mask.ndim == 2:
            valid = valid_mask.float().view(-1)
        else:
            valid = valid_mask.float()
        quality = (iou * valid).unsqueeze(-1)
    return quality


# =========================================================
# TGSN visualization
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



@torch.no_grad()
def save_tgsn_probe_visualization(
    outputs: Dict[str, Any],
    search_tensor: torch.Tensor,
    gt_box_norm: torch.Tensor,
    cfg,
    save_dir: str,
    prefix: str,
) -> None:
    ensure_dir(save_dir)

    tgsn_aux = outputs.get("tgsn_aux", None)
    search_grid = outputs.get("search_grid", None)

    if tgsn_aux is None or search_grid is None:
        return

    gh, gw = search_grid
    out_size = search_tensor.shape[-1]

    gate = tgsn_aux.get("gate", None)                 # [B,N,1]
    similarity = tgsn_aux.get("similarity", None)    # [B,N,1]
    search_token_mask = tgsn_aux.get("search_token_mask", None)  # [B,N] or None

    if gate is None or similarity is None:
        return

    # 첫 번째 샘플만 시각화
    gate_map = gate[0].squeeze(-1).view(gh, gw)
    sim_map = similarity[0].squeeze(-1).view(gh, gw)

    maps = {
        "gate": normalize_map_tensor(gate_map),
        "similarity": normalize_map_tensor(sim_map),
    }

    if search_token_mask is not None:
        maps["gt_token_mask"] = search_token_mask[0].view(gh, gw).float()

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
        plt.savefig(os.path.join(save_dir, f"{prefix}_{name}_map.png"))
        plt.close()

    metrics = {
        "gate_target_mean": None,
        "gate_bg_mean": None,
        "gate_separation": None,
        "sim_target_mean": None,
        "sim_bg_mean": None,
        "sim_separation": None,
    }

    for k in metrics.keys():
        v = tgsn_aux.get(k, None)
        if torch.is_tensor(v):
            if v.numel() == 1:
                metrics[k] = float(v.item())
            else:
                metrics[k] = [float(x) for x in v.detach().cpu().view(-1).tolist()]
        else:
            metrics[k] = v

    with open(os.path.join(save_dir, f"{prefix}_tgsn_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


# =========================================================
# Batch parsing
# =========================================================

def parse_pair_batch(batch: Dict[str, torch.Tensor]):
    template = batch["template"]
    search = batch["search"]
    template_bbox = batch["template_bbox"].float()
    search_bbox = batch["search_bbox"].float()

    template_bbox_seq = batch.get("template_bbox_seq", None)
    if template_bbox_seq is not None:
        template_bbox_seq = template_bbox_seq.float()

    valid = batch["valid"].float()
    target_score = batch["target_score"].float()

    return template, search, template_bbox, search_bbox, template_bbox_seq, valid, target_score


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


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.cuda.amp.GradScaler,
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


def init_empty_history() -> Dict[str, List[float]]:
    return {
        "train_loss": [],
        "train_iou": [],
        "train_score": [],
        "train_score_tgt": [],
        "train_loss_tgsn_gate": [],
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
        "val_gate_target_mean": [],
        "val_gate_bg_mean": [],
        "val_gate_separation": [],
        "val_sim_target_mean": [],
        "val_sim_bg_mean": [],
        "val_sim_separation": [],
        "lr": [],
    }


# =========================================================
# Train / val step
# =========================================================

def run_one_step(
    model,
    criterion,
    batch,
    device,
    cfg,
    is_train: bool,
):
    template, search, template_bbox, search_bbox, template_bbox_seq, valid, target_score = parse_pair_batch(batch)

    template = template.to(device, non_blocking=True)
    search = search.to(device, non_blocking=True)
    template_bbox = template_bbox.to(device, non_blocking=True)
    search_bbox = search_bbox.to(device, non_blocking=True)
    valid = valid.to(device, non_blocking=True)
    target_score = target_score.to(device, non_blocking=True)

    if template_bbox_seq is not None:
        template_bbox_seq = template_bbox_seq.to(device, non_blocking=True)

    outputs = model(
        template=template,
        search=search,
        template_bbox=template_bbox,
        search_bbox=search_bbox,
        template_bbox_seq=template_bbox_seq,
        h_prev_list=None,
        return_aux=True,
    )

    pred_boxes = outputs["pred_boxes"]
    pred_scores = outputs["pred_scores"]

    target_boxes = search_bbox
    target_scores = build_quality_targets(
        pred_boxes=pred_boxes,
        target_boxes=target_boxes,
        valid_mask=valid,
    )
    target_scores = torch.maximum(target_scores, target_score * 0.4)
    target_scores = target_scores.clamp(0.0, 1.0)

    loss, loss_dict = criterion(
        pred_boxes=pred_boxes,
        pred_scores=pred_scores,
        target_boxes=target_boxes,
        target_scores=target_scores,
        tgsn_aux=outputs.get("tgsn_aux", None),
        return_aux=True,
    )

    with torch.no_grad():
        iou = compute_batch_iou(pred_boxes.detach(), target_boxes.detach()).mean()
        score = pred_scores.detach().sigmoid().mean()
        score_tgt = target_scores.detach().mean()

    stats = {
        "loss": float(loss.item()),
        "iou": float(iou.item()),
        "score": float(score.item()),
        "score_tgt": float(score_tgt.item()),
        "loss_tgsn_gate": float(loss_dict.get("loss_tgsn_gate", torch.tensor(0.0)).item()),
        "gate_target_mean": float(loss_dict.get("gate_target_mean", torch.tensor(0.0)).item()),
        "gate_bg_mean": float(loss_dict.get("gate_bg_mean", torch.tensor(0.0)).item()),
        "gate_separation": float(loss_dict.get("gate_separation", torch.tensor(0.0)).item()),
        "sim_target_mean": float(outputs["tgsn_aux"].get("sim_target_mean", torch.tensor([0.0], device=device)).mean().item())
        if outputs.get("tgsn_aux", None) is not None and outputs["tgsn_aux"].get("sim_target_mean", None) is not None
        else 0.0,
        "sim_bg_mean": float(outputs["tgsn_aux"].get("sim_bg_mean", torch.tensor([0.0], device=device)).mean().item())
        if outputs.get("tgsn_aux", None) is not None and outputs["tgsn_aux"].get("sim_bg_mean", None) is not None
        else 0.0,
        "sim_separation": float(outputs["tgsn_aux"].get("sim_separation", torch.tensor([0.0], device=device)).mean().item())
        if outputs.get("tgsn_aux", None) is not None and outputs["tgsn_aux"].get("sim_separation", None) is not None
        else 0.0,
    }

    return loss, loss_dict, stats, outputs, search, target_boxes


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

    loss_meter = AverageMeter("loss")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_tgt_meter = AverageMeter("score_tgt")
    loss_tgsn_gate_meter = AverageMeter("loss_tgsn_gate")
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

        with torch.amp.autocast("cuda", enabled=(cfg.train.amp and device.type == "cuda")):
            loss, loss_dict, stats, outputs, search_tensor, target_boxes = run_one_step(
                model=model,
                criterion=criterion,
                batch=batch,
                device=device,
                cfg=cfg,
                is_train=True,
            )

        if not torch.isfinite(loss):
            print(f"[Warning] Non-finite loss at epoch={epoch}, batch={batch_idx}. Skip.")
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
        gate_target_meter.update(stats["gate_target_mean"], 1)
        gate_bg_meter.update(stats["gate_bg_mean"], 1)
        gate_sep_meter.update(stats["gate_separation"], 1)
        sim_target_meter.update(stats["sim_target_mean"], 1)
        sim_bg_meter.update(stats["sim_bg_mean"], 1)
        sim_sep_meter.update(stats["sim_separation"], 1)

        eta = compute_eta(start_time, batch_idx, num_batches)
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"[Train] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_tgt_meter.avg:.4f} | "
            f"TGSNGate {loss_tgsn_gate_meter.avg:.4f} | "
            f"GateTgt {gate_target_meter.avg:.4f} | "
            f"GateBg {gate_bg_meter.avg:.4f} | "
            f"GateSep {gate_sep_meter.avg:.4f} | "
            f"SimTgt {sim_target_meter.avg:.4f} | "
            f"SimBg {sim_bg_meter.avg:.4f} | "
            f"SimSep {sim_sep_meter.avg:.4f} | "
            f"LR {lr_now:.6e} | ETA {eta}"
        )

        # lightweight preview: first batch only
        if batch_idx == 1:
            ensure_dir(preview_dir)

            save_path = os.path.join(preview_dir, f"train_epoch_{epoch:03d}.jpg")
            title = (
                f"Train E{epoch:03d} "
                f"IoU={stats['iou']:.3f} "
                f"GateSep={stats['gate_separation']:.3f} "
                f"SimSep={stats['sim_separation']:.3f}"
            )
            draw_boxes_on_search_image(
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                pred_box_norm=outputs["pred_boxes"][0].detach().cpu(),
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
            )

            probe_dir = os.path.join(preview_dir, f"train_tgsn_probe_epoch_{epoch:03d}")
            save_tgsn_probe_visualization(
                outputs=outputs,
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                cfg=cfg,
                save_dir=probe_dir,
                prefix=f"train_e{epoch:03d}",
            )

    return {
        "loss": loss_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "score_tgt": score_tgt_meter.avg,
        "loss_tgsn_gate": loss_tgsn_gate_meter.avg,
        "gate_target_mean": gate_target_meter.avg,
        "gate_bg_mean": gate_bg_meter.avg,
        "gate_separation": gate_sep_meter.avg,
        "sim_target_mean": sim_target_meter.avg,
        "sim_bg_mean": sim_bg_meter.avg,
        "sim_separation": sim_sep_meter.avg,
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
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_tgt_meter = AverageMeter("score_tgt")
    loss_tgsn_gate_meter = AverageMeter("loss_tgsn_gate")
    gate_target_meter = AverageMeter("gate_target_mean")
    gate_bg_meter = AverageMeter("gate_bg_mean")
    gate_sep_meter = AverageMeter("gate_separation")
    sim_target_meter = AverageMeter("sim_target_mean")
    sim_bg_meter = AverageMeter("sim_bg_mean")
    sim_sep_meter = AverageMeter("sim_separation")

    num_batches = len(loader)
    start_time = time.time()

    for batch_idx, batch in enumerate(loader, start=1):
        loss, loss_dict, stats, outputs, search_tensor, target_boxes = run_one_step(
            model=model,
            criterion=criterion,
            batch=batch,
            device=device,
            cfg=cfg,
            is_train=False,
        )

        if not torch.isfinite(loss):
            continue

        loss_meter.update(stats["loss"], 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_tgt_meter.update(stats["score_tgt"], 1)
        loss_tgsn_gate_meter.update(stats["loss_tgsn_gate"], 1)
        gate_target_meter.update(stats["gate_target_mean"], 1)
        gate_bg_meter.update(stats["gate_bg_mean"], 1)
        gate_sep_meter.update(stats["gate_separation"], 1)
        sim_target_meter.update(stats["sim_target_mean"], 1)
        sim_bg_meter.update(stats["sim_bg_mean"], 1)
        sim_sep_meter.update(stats["sim_separation"], 1)

        eta = compute_eta(start_time, batch_idx, num_batches)

        print(
            f"[Valid] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_tgt_meter.avg:.4f} | "
            f"TGSNGate {loss_tgsn_gate_meter.avg:.4f} | "
            f"GateTgt {gate_target_meter.avg:.4f} | "
            f"GateBg {gate_bg_meter.avg:.4f} | "
            f"GateSep {gate_sep_meter.avg:.4f} | "
            f"SimTgt {sim_target_meter.avg:.4f} | "
            f"SimBg {sim_bg_meter.avg:.4f} | "
            f"SimSep {sim_sep_meter.avg:.4f} | "
            f"ETA {eta}"
        )

        if batch_idx == 1:
            ensure_dir(preview_dir)

            save_path = os.path.join(preview_dir, f"val_epoch_{epoch:03d}.jpg")
            title = (
                f"Val E{epoch:03d} "
                f"IoU={stats['iou']:.3f} "
                f"GateSep={stats['gate_separation']:.3f} "
                f"SimSep={stats['sim_separation']:.3f}"
            )
            draw_boxes_on_search_image(
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                pred_box_norm=outputs["pred_boxes"][0].detach().cpu(),
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
            )

            probe_dir = os.path.join(preview_dir, f"val_tgsn_probe_epoch_{epoch:03d}")
            save_tgsn_probe_visualization(
                outputs=outputs,
                search_tensor=search_tensor[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                cfg=cfg,
                save_dir=probe_dir,
                prefix=f"val_e{epoch:03d}",
            )

    return {
        "loss": loss_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "score_tgt": score_tgt_meter.avg,
        "loss_tgsn_gate": loss_tgsn_gate_meter.avg,
        "gate_target_mean": gate_target_meter.avg,
        "gate_bg_mean": gate_bg_meter.avg,
        "gate_separation": gate_sep_meter.avg,
        "sim_target_mean": sim_target_meter.avg,
        "sim_bg_mean": sim_bg_meter.avg,
        "sim_separation": sim_sep_meter.avg,
    }


# =========================================================
# Main
# =========================================================

def main():
    cfg = get_config()

    # --------------------------------------------------
    # Minimal TGSN ablation mode
    # --------------------------------------------------
    cfg.model.use_tgsn = True
    cfg.model.use_sa_assm = False
    cfg.model.use_air = False

    # keep confirmation fast
    cfg.train.batch_size = min(cfg.train.batch_size, 4)
    cfg.train.num_workers = min(cfg.train.num_workers, 2)
    cfg.train.prefetch_factor = 2
    cfg.train.print_freq = 1

    # lighter validation for quick confirmation
    cfg.data.samples_per_epoch = min(cfg.data.samples_per_epoch, 2000)

    set_seed(cfg.train.seed)

    device = get_device()
    print(f"[Device] {device}")

    exp_name = f"{cfg.train.exp_name}_tgsn_minimal"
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
            f"TGSNGate {train_stats['loss_tgsn_gate']:.4f} | "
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