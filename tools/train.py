# tools/train.py

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from configs.default import get_config
from datasets.transforms import build_eval_transforms, build_train_transforms
from datasets.tracking_dataset import GOT10KTrackingDataset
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
    to_device,
)


# =========================================================
# Utils
# =========================================================
def denormalize_image_tensor(
    x: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> torch.Tensor:
    """
    x: [3, H, W], normalized tensor
    return: [3, H, W] in [0, 1]
    """
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    x = x * std_t + mean_t
    return x.clamp(0.0, 1.0)


def tensor_to_pil_image(x: torch.Tensor) -> Image.Image:
    """
    x: [3, H, W] in [0, 1]
    """
    x = x.detach().cpu().clamp(0.0, 1.0)
    x = (x * 255.0).byte()
    x = x.permute(1, 2, 0).numpy()
    return Image.fromarray(x)


def cxcywh_norm_to_xyxy_pixel(box: torch.Tensor, size: int) -> torch.Tensor:
    """
    box: [4] normalized cxcywh
    return: [4] pixel xyxy
    """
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
    """
    Draw GT (green) and prediction (red) on search image.
    """
    img = denormalize_image_tensor(search_tensor, mean, std)
    img_pil = tensor_to_pil_image(img)
    draw = ImageDraw.Draw(img_pil)

    size = img_pil.size[0]

    gt_xyxy = cxcywh_norm_to_xyxy_pixel(gt_box_norm.detach().cpu(), size)
    pred_xyxy = cxcywh_norm_to_xyxy_pixel(pred_box_norm.detach().cpu(), size)

    gt_xyxy = [float(v) for v in gt_xyxy.tolist()]
    pred_xyxy = [float(v) for v in pred_xyxy.tolist()]

    draw.rectangle(gt_xyxy, outline=(0, 255, 0), width=3)
    draw.rectangle(pred_xyxy, outline=(255, 0, 0), width=3)

    if title_text:
        draw.text((5, 5), title_text, fill=(255, 255, 0))

    img_pil.save(save_path)


def save_training_curves(history: Dict[str, List[float]], save_dir: str) -> None:
    ensure_dir(save_dir)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    # loss
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training / Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curve.png"))
    plt.close()

    # IoU
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_iou"], label="train_iou")
    plt.plot(epochs, history["val_iou"], label="val_iou")
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.title("Training / Validation IoU")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "iou_curve.png"))
    plt.close()

    # score
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_score"], label="train_score")
    plt.plot(epochs, history["val_score"], label="val_score")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Training / Validation Quality Score")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "score_curve.png"))
    plt.close()

    # lr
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


def save_history_json(history: Dict[str, List[float]], save_path: str) -> None:
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def compute_batch_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    """
    pred_boxes / target_boxes: [B, 4] normalized cxcywh
    return: [B]
    """
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
    target_xyxy = box_cxcywh_to_xyxy(target_boxes)
    iou = matched_box_iou(pred_xyxy, target_xyxy)
    return iou.clamp(0.0, 1.0)


def build_quality_targets(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Quality-aware classification target.
    Instead of supervising pred_scores with all-ones, use detached IoU.
    This prevents score collapse to 1.0.

    pred_boxes : [B,4]
    target_boxes : [B,4]
    valid_mask : [B,1] or [B]
    return : [B,1] in [0,1]
    """
    with torch.no_grad():
        iou = compute_batch_iou(pred_boxes.detach(), target_boxes.detach())  # [B]
        if valid_mask.ndim == 2:
            valid = valid_mask.float().view(-1)
        else:
            valid = valid_mask.float()
        quality = (iou * valid).unsqueeze(-1)
    return quality


def get_num_workers(cfg) -> int:
    return int(getattr(cfg.train, "num_workers", 4))


class WarmupCosineScheduler:
    """
    Per-epoch warmup + cosine decay.
    """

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


# =========================================================
# Train / Val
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

    num_batches = len(loader)

    for batch_idx, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)

        template = batch["template"]
        search = batch["search"]
        target_boxes = batch["search_bbox"].float()
        valid_mask = batch["valid"].float()

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(cfg.train.amp and device.type == "cuda")):
            outputs = model(
                template=template,
                search=search,
                h_prev_list=None,
                return_aux=False,
            )

            pred_boxes = outputs["pred_boxes"]
            pred_scores = outputs["pred_scores"]

            # 핵심 수정:
            # all-ones target 대신 detached IoU 기반 quality target 사용
            target_scores = build_quality_targets(
                pred_boxes=pred_boxes,
                target_boxes=target_boxes,
                valid_mask=valid_mask,
            )

            loss, loss_dict = criterion(
                pred_boxes=pred_boxes,
                pred_scores=pred_scores,
                target_boxes=target_boxes,
                target_scores=target_scores,
                return_aux=True,
            )

        if not torch.isfinite(loss):
            print(
                f"[Warning] Non-finite loss detected at epoch={epoch}, batch={batch_idx}. "
                f"Skipping this batch."
            )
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

        with torch.no_grad():
            iou = compute_batch_iou(pred_boxes.detach(), target_boxes.detach()).mean().item()
            score_mean = pred_scores.detach().sigmoid().mean().item()
            score_target_mean = target_scores.detach().mean().item()

        bs = template.shape[0]
        loss_meter.update(loss.item(), bs)
        cls_meter.update(loss_dict["loss_cls"].item(), bs)
        l1_meter.update(loss_dict["loss_l1"].item(), bs)
        giou_meter.update(loss_dict["loss_giou"].item(), bs)
        iou_meter.update(iou, bs)
        score_meter.update(score_mean, bs)
        score_target_meter.update(score_target_mean, bs)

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
            f"LR {lr_now:.6e} | "
            f"ETA {epoch_eta}"
        )

        if batch_idx == 1:
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"train_epoch_{epoch:03d}.jpg")
            title = (
                f"Train E{epoch:03d} "
                f"IoU={iou:.3f} PredScore={score_mean:.3f} TgtScore={score_target_mean:.3f}"
            )
            draw_boxes_on_search_image(
                search_tensor=search[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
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

    num_batches = len(loader)
    start_time = time.time()

    for batch_idx, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)

        template = batch["template"]
        search = batch["search"]
        target_boxes = batch["search_bbox"].float()
        valid_mask = batch["valid"].float()

        outputs = model(
            template=template,
            search=search,
            h_prev_list=None,
            return_aux=False,
        )

        pred_boxes = outputs["pred_boxes"]
        pred_scores = outputs["pred_scores"]

        target_scores = build_quality_targets(
            pred_boxes=pred_boxes,
            target_boxes=target_boxes,
            valid_mask=valid_mask,
        )

        loss, loss_dict = criterion(
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            target_boxes=target_boxes,
            target_scores=target_scores,
            return_aux=True,
        )

        iou = compute_batch_iou(pred_boxes, target_boxes).mean().item()
        score_mean = pred_scores.sigmoid().mean().item()
        score_target_mean = target_scores.mean().item()

        bs = template.shape[0]
        loss_meter.update(loss.item(), bs)
        cls_meter.update(loss_dict["loss_cls"].item(), bs)
        l1_meter.update(loss_dict["loss_l1"].item(), bs)
        giou_meter.update(loss_dict["loss_giou"].item(), bs)
        iou_meter.update(iou, bs)
        score_meter.update(score_mean, bs)
        score_target_meter.update(score_target_mean, bs)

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
            f"ETA {eta}"
        )

        if batch_idx == 1:
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"val_epoch_{epoch:03d}.jpg")
            title = (
                f"Val E{epoch:03d} "
                f"IoU={iou:.3f} PredScore={score_mean:.3f} TgtScore={score_target_mean:.3f}"
            )
            draw_boxes_on_search_image(
                search_tensor=search[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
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
    }


# =========================================================
# Main
# =========================================================
def main():
    cfg = get_config()
    set_seed(cfg.train.seed)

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

    # --------------------------------------------------
    # Datasets / Loaders
    # --------------------------------------------------
    train_tf = build_train_transforms(cfg)
    val_tf = build_eval_transforms(cfg)

    train_dataset = GOT10KTrackingDataset(
        cfg=cfg,
        split="train",
        transform=train_tf,
        normalize=False,
    )
    val_dataset = GOT10KTrackingDataset(
        cfg=cfg,
        split="val",
        transform=val_tf,
        normalize=False,
    )

    num_workers = get_num_workers(cfg)
    pin_memory = bool(getattr(cfg.train, "pin_memory", True))
    persistent_workers = num_workers > 0
    prefetch_factor = int(getattr(cfg.train, "prefetch_factor", 2)) if num_workers > 0 else None

    train_loader_kwargs = dict(
        dataset=train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,   # 중요: 반드시 True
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

    # --------------------------------------------------
    # Model / Criterion / Optimizer / Scheduler
    # --------------------------------------------------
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

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.train.amp and device.type == "cuda"))

    print(f"[Model] parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"[Train Dataset] {len(train_dataset):,}")
    print(f"[Val Dataset] {len(val_dataset):,}")
    print(f"[Batch Size] {cfg.train.batch_size}")
    print(f"[Num Workers] {num_workers}")
    print(f"[Warmup Epochs] {warmup_epochs}")

    # --------------------------------------------------
    # History
    # --------------------------------------------------
    history = {
        "train_loss": [],
        "train_cls": [],
        "train_l1": [],
        "train_giou": [],
        "train_iou": [],
        "train_score": [],
        "val_loss": [],
        "val_cls": [],
        "val_l1": [],
        "val_giou": [],
        "val_iou": [],
        "val_score": [],
        "lr": [],
    }

    best_val_iou = -1.0
    global_start_time = time.time()

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------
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
        remaining = (total_elapsed / epoch) * (cfg.train.epochs - epoch)

        history["train_loss"].append(train_stats["loss"])
        history["train_cls"].append(train_stats["cls"])
        history["train_l1"].append(train_stats["l1"])
        history["train_giou"].append(train_stats["giou"])
        history["train_iou"].append(train_stats["iou"])
        history["train_score"].append(train_stats["score"])

        history["val_loss"].append(val_stats["loss"])
        history["val_cls"].append(val_stats["cls"])
        history["val_l1"].append(val_stats["l1"])
        history["val_giou"].append(val_stats["giou"])
        history["val_iou"].append(val_stats["iou"])
        history["val_score"].append(val_stats["score"])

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
            f"Score {train_stats['score']:.4f}"
        )
        print(
            f"[Valid] Loss {val_stats['loss']:.4f} | "
            f"Cls {val_stats['cls']:.4f} | "
            f"L1 {val_stats['l1']:.4f} | "
            f"GIoU {val_stats['giou']:.4f} | "
            f"IoU {val_stats['iou']:.4f} | "
            f"Score {val_stats['score']:.4f}"
        )
        print(f"[LR] {optimizer.param_groups[0]['lr']:.6e}")
        print("-" * 120)

        # latest
        latest_path = os.path.join(ckpt_dir, "latest.pth")
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            history=history,
            save_path=latest_path,
        )

        # epoch checkpoint
        epoch_path = os.path.join(
            ckpt_dir,
            f"epoch_{epoch:03d}_valIoU_{val_stats['iou']:.4f}_valLoss_{val_stats['loss']:.4f}.pth",
        )
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            history=history,
            save_path=epoch_path,
        )

        # best
        if val_stats["iou"] > best_val_iou:
            best_val_iou = val_stats["iou"]
            best_path = os.path.join(ckpt_dir, "best.pth")
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                history=history,
                save_path=best_path,
            )
            print(f"[Best Updated] epoch={epoch:03d} | val_iou={best_val_iou:.4f}")

    print("\nTraining completed.")
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print(f"Artifacts saved to: {exp_dir}")


if __name__ == "__main__":
    main()