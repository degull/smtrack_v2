# tools/train_stage2.py

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

torch.autograd.set_detect_anomaly(True)

from configs.default import get_config
from datasets.tracking_dataset import GOT10KTrackingDataset, build_default_bbox_pair_transform
from losses.tracking_loss import build_tracking_loss_from_config
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.bbox_ops import matched_box_iou
from utils.misc import (
    AverageMeter,
    compute_eta,
    ensure_dir,
    format_time,
    get_device,
    set_seed,
)

from tools.train import (
    WarmupCosineScheduler,
    count_trainable_parameters,
    init_empty_history,
    save_checkpoint,
    validate_one_epoch,
    run_sequence_rollout,
    draw_boxes_on_search_image,
    save_tgsn_probe_visualization,
    sanitize_cxcywh_unit,
)


# =========================================================
# Checkpoint / optimizer helpers
# =========================================================

def load_stage1_checkpoint(model, ckpt_path: str, device):
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Stage1 checkpoint not found: {ckpt_path}")

    print(f"[Load Stage1 TGSN checkpoint] {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)

    print("[Checkpoint loaded]")
    print(f"  missing keys   : {len(missing)}")
    print(f"  unexpected keys: {len(unexpected)}")
    if missing:
        print("  missing sample:", missing[:10])
    if unexpected:
        print("  unexpected sample:", unexpected[:10])
    return ckpt


def set_stage2_trainable(model):
    for p in model.parameters():
        p.requires_grad = False

    for name in ["patch_embed", "tgsn", "backbone", "air", "box_head"]:
        module = getattr(model, name, None)
        if module is not None:
            for p in module.parameters():
                p.requires_grad = True

    module = getattr(model, "sa_assm", None)
    if module is not None:
        for p in module.parameters():
            p.requires_grad = False


def build_stage2_optimizer(model, cfg):
    tgsn_params = []
    main_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("tgsn") or name.startswith("patch_embed"):
            tgsn_params.append(p)
        else:
            main_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": tgsn_params,
                "lr": float(cfg.train.lr) * 0.2,
                "weight_decay": float(cfg.train.weight_decay),
            },
            {
                "params": main_params,
                "lr": float(cfg.train.lr),
                "weight_decay": float(cfg.train.weight_decay),
            },
        ],
        betas=(0.9, 0.999),
    )

    print("[Optimizer]")
    print(f"  tgsn/patch lr : {float(cfg.train.lr) * 0.2:.6e}")
    print(f"  main lr       : {float(cfg.train.lr):.6e}")
    print(f"  tgsn params   : {sum(p.numel() for p in tgsn_params):,}")
    print(f"  main params   : {sum(p.numel() for p in main_params):,}")
    return optimizer


def append_history(history, train_stats, val_stats, optimizer):
    history["train_loss"].append(train_stats["loss"])
    history["train_iou"].append(train_stats["iou"])
    history["train_score"].append(train_stats["score"])
    history["train_score_tgt"].append(train_stats["score_tgt"])
    history["train_loss_tgsn_gate"].append(train_stats["loss_tgsn_gate"])
    history["train_loss_tgsn_sep"].append(train_stats["loss_tgsn_sep"])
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
    history["val_loss_tgsn_sep"].append(val_stats["loss_tgsn_sep"])
    history["val_gate_target_mean"].append(val_stats["gate_target_mean"])
    history["val_gate_bg_mean"].append(val_stats["gate_bg_mean"])
    history["val_gate_separation"].append(val_stats["gate_separation"])
    history["val_sim_target_mean"].append(val_stats["sim_target_mean"])
    history["val_sim_bg_mean"].append(val_stats["sim_bg_mean"])
    history["val_sim_separation"].append(val_stats["sim_separation"])
    history["lr"].append(float(optimizer.param_groups[-1]["lr"]))


# =========================================================
# Tracking metric helpers
# =========================================================

def read_xywh_txt(path: str) -> List[List[float]]:
    boxes: List[List[float]] = []
    if not os.path.isfile(path):
        return boxes

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip().replace(",", " ")
            if not line:
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                boxes.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
            except ValueError:
                continue
    return boxes


def xywh_to_xyxy_tensor(boxes: List[List[float]]) -> torch.Tensor:
    if len(boxes) == 0:
        return torch.zeros((0, 4), dtype=torch.float32)
    x = torch.tensor(boxes, dtype=torch.float32)
    return torch.stack([x[:, 0], x[:, 1], x[:, 0] + x[:, 2], x[:, 1] + x[:, 3]], dim=-1)


def find_pred_boxes_file(output_dir: str) -> Optional[str]:
    candidates = [
        os.path.join(output_dir, "pred_bboxes.txt"),
        os.path.join(output_dir, "tracking_result.txt"),
        os.path.join(output_dir, "result.txt"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c

    for root, _, files in os.walk(output_dir):
        for name in files:
            if name.endswith(".txt") and ("bbox" in name.lower() or "result" in name.lower()):
                return os.path.join(root, name)
    return None


def find_debug_json(output_dir: str) -> Optional[str]:
    for root, _, files in os.walk(output_dir):
        for name in files:
            if name.endswith(".json") and ("debug" in name.lower() or "summary" in name.lower()):
                return os.path.join(root, name)
    return None


def compute_tracking_metrics_from_files(sequence_dir: str, output_dir: str) -> Dict[str, Any]:
    gt_path = os.path.join(sequence_dir, "groundtruth.txt")
    pred_path = find_pred_boxes_file(output_dir)

    if pred_path is None or not os.path.isfile(gt_path):
        return {
            "available": False,
            "reason": "missing prediction or groundtruth file",
            "pred_path": pred_path,
            "gt_path": gt_path,
        }

    gt_boxes = read_xywh_txt(gt_path)
    pred_boxes = read_xywh_txt(pred_path)
    n = min(len(gt_boxes), len(pred_boxes))
    if n <= 1:
        return {
            "available": False,
            "reason": "not enough boxes",
            "pred_path": pred_path,
            "gt_path": gt_path,
            "num_gt": len(gt_boxes),
            "num_pred": len(pred_boxes),
        }

    gt_xyxy = xywh_to_xyxy_tensor(gt_boxes[:n])
    pred_xyxy = xywh_to_xyxy_tensor(pred_boxes[:n])
    ious = matched_box_iou(pred_xyxy, gt_xyxy).detach().cpu()

    ao = float(ious.mean().item())
    sr05 = float((ious >= 0.5).float().mean().item())
    sr075 = float((ious >= 0.75).float().mean().item())

    drift_thr = 0.2
    drift_mask = ious < drift_thr
    drift_rate = float(drift_mask.float().mean().item())

    max_drift_streak = 0
    cur = 0
    first_drift_frame = None
    for i, v in enumerate(drift_mask.tolist()):
        if v:
            cur += 1
            if first_drift_frame is None:
                first_drift_frame = i + 1
            max_drift_streak = max(max_drift_streak, cur)
        else:
            cur = 0

    return {
        "available": True,
        "pred_path": pred_path,
        "gt_path": gt_path,
        "num_frames": int(n),
        "AO": ao,
        "SR0.5": sr05,
        "SR0.75": sr075,
        "drift_threshold": drift_thr,
        "drift_rate": drift_rate,
        "max_drift_streak": int(max_drift_streak),
        "first_drift_frame": first_drift_frame,
        "last_iou": float(ious[-1].item()),
        "min_iou": float(ious.min().item()),
        "max_iou": float(ious.max().item()),
    }


def save_tracking_summary(output_dir: str, summary: Dict[str, Any]) -> None:
    ensure_dir(output_dir)
    path = os.path.join(output_dir, "tracking_metrics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


# =========================================================
# Mid / epoch inference
# =========================================================

def run_infer_and_score(cfg, ckpt_path: str, output_dir: str, sequence_dir: str, tag: str):
    ensure_dir(output_dir)

    cmd = [
        sys.executable,
        os.path.join(ROOT, "tools", "infer.py"),
        "--checkpoint", ckpt_path,
        "--sequence_dir", sequence_dir,
        "--output_dir", output_dir,
        "--save_video",
        "--save_debug_json",
    ]

    print("\n" + "=" * 100)
    print(f"[{tag}]")
    print(" ".join(cmd))
    print("=" * 100)

    try:
        subprocess.run(cmd, check=False)
    except Exception as e:
        print(f"[{tag} Warning] infer failed: {e}")

    metrics = compute_tracking_metrics_from_files(sequence_dir, output_dir)
    metrics["debug_json"] = find_debug_json(output_dir)
    metrics["output_dir"] = output_dir
    metrics["checkpoint"] = ckpt_path
    save_tracking_summary(output_dir, metrics)

    if metrics.get("available", False):
        print(
            f"[{tag} Metrics] "
            f"AO={metrics['AO']:.4f} | "
            f"SR0.5={metrics['SR0.5']:.4f} | "
            f"SR0.75={metrics['SR0.75']:.4f} | "
            f"DriftRate={metrics['drift_rate']:.4f} | "
            f"MaxDriftStreak={metrics['max_drift_streak']} | "
            f"LastIoU={metrics['last_iou']:.4f}"
        )
    else:
        print(f"[{tag} Metrics] unavailable | reason={metrics.get('reason')}")

    return metrics


def run_mid_infer(cfg, model, optimizer, scheduler, scaler, history, epoch: int, batch_idx: int, ckpt_dir: str):
    infer_interval = int(getattr(cfg.train, "mid_infer_interval", 1000))
    if infer_interval <= 0:
        return None
    if batch_idx <= 0 or batch_idx % infer_interval != 0:
        return None

    sequence_dir = getattr(cfg.train, "mid_infer_sequence_dir", None)
    if sequence_dir is None or not os.path.isdir(sequence_dir):
        print(f"[Mid Infer Skip] invalid sequence_dir: {sequence_dir}")
        return None

    temp_ckpt = os.path.join(ckpt_dir, f"mid_epoch_{epoch:03d}_batch_{batch_idx:05d}.pth")
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        epoch=epoch,
        history=history,
        save_path=temp_ckpt,
    )

    output_dir = os.path.join(
        cfg.train.output_dir,
        cfg.train.exp_name,
        "mid_video",
        f"epoch_{epoch:03d}_batch_{batch_idx:05d}",
    )

    return run_infer_and_score(
        cfg=cfg,
        ckpt_path=temp_ckpt,
        output_dir=output_dir,
        sequence_dir=sequence_dir,
        tag=f"Mid Infer epoch={epoch} batch={batch_idx}",
    )


def run_epoch_infer(cfg, ckpt_path: str, epoch: int):
    if not bool(getattr(cfg.train, "run_epoch_infer", True)):
        return None

    sequence_dir = getattr(
        cfg.train,
        "epoch_infer_sequence_dir",
        "E:/SMTrack_v2/data/GOT10K/train/GOT-10k_Train_000002",
    )
    if sequence_dir is None or not os.path.isdir(sequence_dir):
        print(f"[Epoch Infer Skip] invalid sequence_dir: {sequence_dir}")
        return None

    output_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name, "epoch_infer", f"epoch_{epoch:03d}")
    return run_infer_and_score(
        cfg=cfg,
        ckpt_path=ckpt_path,
        output_dir=output_dir,
        sequence_dir=sequence_dir,
        tag=f"Epoch Infer epoch={epoch}",
    )


# =========================================================
# Stage2 visualization
# =========================================================

def maybe_save_train_visualization(
    cfg,
    outputs,
    search_tensor,
    target_boxes,
    stats: Dict[str, float],
    epoch: int,
    batch_idx: int,
    num_batches: int,
    preview_dir: str,
    lr_now: float,
):
    vis_interval = int(getattr(cfg.train, "mid_vis_interval", 500))
    if outputs is None or search_tensor is None or target_boxes is None:
        return
    if not (batch_idx == 1 or (vis_interval > 0 and batch_idx % vis_interval == 0)):
        return

    ensure_dir(preview_dir)

    vis_metrics = {
        "epoch": int(epoch),
        "batch": int(batch_idx),
        "num_batches": int(num_batches),
        "mode": "train",
        "phase": "full",
        "loss": float(stats["loss"]),
        "iou": float(stats["iou"]),
        "score_raw": float(stats["score"]),
        "score_tgt": float(stats["score_tgt"]),
        "tgsn_gate_loss": float(stats["loss_tgsn_gate"]),
        "tgsn_sep_loss": float(stats["loss_tgsn_sep"]),
        "gate_target_mean": float(stats["gate_target_mean"]),
        "gate_bg_mean": float(stats["gate_bg_mean"]),
        "gate_sep": float(stats["gate_separation"]),
        "sim_target_mean": float(stats["sim_target_mean"]),
        "sim_bg_mean": float(stats["sim_bg_mean"]),
        "sim_sep": float(stats["sim_separation"]),
        "lr": float(lr_now),
    }

    save_path = os.path.join(preview_dir, f"train_epoch_{epoch:03d}_batch_{batch_idx:05d}.jpg")
    title = f"Train E{epoch:03d} B{batch_idx:05d} [full]"

    draw_boxes_on_search_image(
        search_tensor=search_tensor[0].detach().cpu(),
        gt_box_norm=target_boxes[0].detach().cpu(),
        pred_box_norm=sanitize_cxcywh_unit(outputs["pred_boxes"].detach().cpu())[0],
        mean=cfg.data.mean,
        std=cfg.data.std,
        save_path=save_path,
        title_text=title,
        metrics=vis_metrics,
    )

    probe_dir = os.path.join(preview_dir, f"train_tgsn_probe_epoch_{epoch:03d}_batch_{batch_idx:05d}")
    save_tgsn_probe_visualization(
        outputs=outputs,
        search_tensor=search_tensor[0].detach().cpu(),
        gt_box_norm=target_boxes[0].detach().cpu(),
        cfg=cfg,
        save_dir=probe_dir,
        prefix=f"train_e{epoch:03d}_b{batch_idx:05d}",
        extra_metrics=vis_metrics,
    )

    print(f"[Saved Train Visualization] {save_path}")
    print(f"[Saved TGSN Probe] {probe_dir}")


# =========================================================
# Stage2 train loop with mid infer
# =========================================================

def train_one_epoch_stage2(
    model,
    criterion,
    optimizer,
    scheduler,
    scaler,
    loader,
    device,
    cfg,
    epoch: int,
    total_epochs: int,
    preview_dir: str,
    ckpt_dir: str,
    history: Dict[str, List[float]],
):
    model.train()
    phase = "full"
    cfg.train.current_phase = "full"

    loss_meter = AverageMeter("loss")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_tgt_meter = AverageMeter("score_tgt")
    loss_tgsn_gate_meter = AverageMeter("loss_tgsn_gate")
    loss_tgsn_sep_meter = AverageMeter("loss_tgsn_sep")
    gate_target_meter = AverageMeter("gate_target_mean")
    gate_bg_meter = AverageMeter("gate_bg_mean")
    gate_sep_meter = AverageMeter("gate_separation")
    sim_target_meter = AverageMeter("sim_target_mean")
    sim_bg_meter = AverageMeter("sim_bg_mean")
    sim_sep_meter = AverageMeter("sim_separation")

    num_batches = len(loader)
    start_time = time.time()
    mid_metrics_history = []

    for batch_idx, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=(cfg.train.amp and device.type == "cuda")):
            loss, stats, outputs, search_tensor, target_boxes = run_sequence_rollout(
                model=model,
                criterion=criterion,
                batch=batch,
                device=device,
                cfg=cfg,
                epoch=epoch,
                is_train=True,
            )

        if (loss is None) or bool(stats.get("skip_batch", False)):
            print(
                f"[Warning] Skip train batch epoch={epoch}, batch={batch_idx} | "
                f"reason={stats.get('skip_reason', 'unknown')}"
            )
            optimizer.zero_grad(set_to_none=True)
            continue

        if not torch.isfinite(loss):
            print(f"[Warning] Non-finite loss at epoch={epoch}, batch={batch_idx}. Skip.")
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

        loss_meter.update(stats["loss"], 1)
        iou_meter.update(stats["iou"], 1)
        score_meter.update(stats["score"], 1)
        score_tgt_meter.update(stats["score_tgt"], 1)
        loss_tgsn_gate_meter.update(stats["loss_tgsn_gate"], 1)
        loss_tgsn_sep_meter.update(stats["loss_tgsn_sep"], 1)
        gate_target_meter.update(stats["gate_target_mean"], 1)
        gate_bg_meter.update(stats["gate_bg_mean"], 1)
        gate_sep_meter.update(stats["gate_separation"], 1)
        sim_target_meter.update(stats["sim_target_mean"], 1)
        sim_bg_meter.update(stats["sim_bg_mean"], 1)
        sim_sep_meter.update(stats["sim_separation"], 1)

        eta = compute_eta(start_time, batch_idx, num_batches)
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"[Train][{phase}] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"ScoreRaw {score_meter.avg:.4f} | "
            f"ScoreTgt {score_tgt_meter.avg:.4f} | "
            f"TGSNGate {loss_tgsn_gate_meter.avg:.4f} | "
            f"TGSNSep {loss_tgsn_sep_meter.avg:.4f} | "
            f"GateTgt {gate_target_meter.avg:.4f} | "
            f"GateBg {gate_bg_meter.avg:.4f} | "
            f"GateSep {gate_sep_meter.avg:.4f} | "
            f"SimTgt {sim_target_meter.avg:.4f} | "
            f"SimBg {sim_bg_meter.avg:.4f} | "
            f"SimSep {sim_sep_meter.avg:.4f} | "
            f"LR {lr_now:.6e} | ETA {eta}"
        )

        maybe_save_train_visualization(
            cfg=cfg,
            outputs=outputs,
            search_tensor=search_tensor,
            target_boxes=target_boxes,
            stats=stats,
            epoch=epoch,
            batch_idx=batch_idx,
            num_batches=num_batches,
            preview_dir=preview_dir,
            lr_now=lr_now,
        )

        mid_metrics = run_mid_infer(
            cfg=cfg,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            history=history,
            epoch=epoch,
            batch_idx=batch_idx,
            ckpt_dir=ckpt_dir,
        )
        if mid_metrics is not None:
            mid_metrics_history.append({"epoch": epoch, "batch": batch_idx, "metrics": mid_metrics})

    return {
        "loss": loss_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "score_tgt": score_tgt_meter.avg,
        "loss_tgsn_gate": loss_tgsn_gate_meter.avg,
        "loss_tgsn_sep": loss_tgsn_sep_meter.avg,
        "gate_target_mean": gate_target_meter.avg,
        "gate_bg_mean": gate_bg_meter.avg,
        "gate_separation": gate_sep_meter.avg,
        "sim_target_mean": sim_target_meter.avg,
        "sim_bg_mean": sim_bg_meter.avg,
        "sim_separation": sim_sep_meter.avg,
        "phase": phase,
        "mid_metrics_history": mid_metrics_history,
    }


# =========================================================
# Main
# =========================================================

def main():
    cfg = get_config()

    cfg.train.stage1_checkpoint = (
        "E:/SMTrack_v2/checkpoints/smtrack_sair_tgsn_only_then_full/checkpoints/"
        "epoch_005_phase_tgsn_only_valIoU_1.0000_valLoss_1.4555.pth"
    )

    cfg.model.use_tgsn = True
    cfg.model.use_sa_assm = False
    cfg.model.use_air = True
    cfg.model.use_tgsn_anchor = True

    cfg.model.tgsn_anchor_gain = 0.80
    cfg.model.backbone_mix_gain = 0.20
    cfg.model.input_residual_gain = 0.10
    cfg.model.use_gate_guided_anchor = True
    cfg.model.anchor_gate_strength = 0.50
    cfg.model.use_anchor_norm_balancing = True

    cfg.model.air_prior_floor = 0.10
    cfg.model.air_prior_ceiling = 0.90
    cfg.model.air_prior_smoothing = 0.85
    cfg.model.air_enhance_gain = 0.10
    cfg.model.air_suppress_gain = 0.04
    cfg.model.air_keep_x_ratio = 0.20
    cfg.model.air_ffn_gain = 0.02

    cfg.train.tgsn_only_epochs = 0
    cfg.train.current_phase = "full"
    cfg.train.exp_name = "smtrack_sair_stage2_tgsn_sasm_air_head"

    cfg.train.lr = 1e-5
    cfg.train.min_lr = 1e-7
    cfg.train.amp = False
    cfg.train.clip_grad = 3.0
    cfg.train.warmup_epochs = 3

    cfg.train.batch_size = 2
    cfg.train.num_workers = 2
    cfg.train.prefetch_factor = 2
    cfg.train.print_freq = 1

    cfg.data.samples_per_epoch = 20000
    cfg.data.sequence_length = 5
    cfg.data.train_sequence_length = 5
    cfg.data.val_sequence_length = 5
    cfg.data.num_templates = 4

    # 저장 주기
    cfg.train.mid_vis_interval = 500
    cfg.train.mid_infer_interval = 1000
    cfg.train.mid_infer_sequence_dir = "E:/SMTrack_v2/data/GOT10K/train/GOT-10k_Train_000002"
    cfg.train.run_epoch_infer = True
    cfg.train.epoch_infer_sequence_dir = "E:/SMTrack_v2/data/GOT10K/train/GOT-10k_Train_000002"

    cfg.train.teacher_force_prob = 0.30
    cfg.train.use_teacher_force_schedule = True
    cfg.train.teacher_force_prob_start = 0.30
    cfg.train.teacher_force_prob_mid = 0.15
    cfg.train.teacher_force_prob_end = 0.05
    cfg.train.teacher_force_mid_epoch = 10
    cfg.train.teacher_force_end_epoch = 30

    cfg.train.rollout_box_blend_alpha = 0.25
    cfg.train.rollout_max_center_shift = 0.10
    cfg.train.rollout_min_scale = 0.90
    cfg.train.rollout_max_scale = 1.15

    cfg.train.size_loss_weight = 1.0
    cfg.train.aspect_loss_weight = 0.5
    cfg.train.temporal_box_smooth_weight = 0.3

    cfg.train.use_template_update_training = True
    cfg.train.template_update_warmup_epoch = 8
    cfg.train.train_template_update_interval = 5
    cfg.train.train_template_update_score_threshold = 0.55
    cfg.train.keep_initial_template = True

    cfg.loss.tgsn_gate_weight = 0.3
    cfg.loss.tgsn_sep_weight = 1.0
    cfg.loss.tgsn_gate_boost = 3.0
    cfg.loss.tgsn_pos_weight = 2.0

    set_seed(cfg.train.seed)
    device = get_device()
    print(f"[Device] {device}")

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    vis_dir = os.path.join(exp_dir, "visualizations")
    ensure_dir(exp_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)

    print(f"[Save Root] {exp_dir}")
    print(f"[Visualization Dir] {vis_dir}")
    print(f"[Checkpoint Dir] {ckpt_dir}")
    print(f"[Mid Video Dir] {os.path.join(exp_dir, 'mid_video')}")
    print(f"[Epoch Video Dir] {os.path.join(exp_dir, 'epoch_infer')}")
    print(f"[Save Schedule] images: batch 1 and every {cfg.train.mid_vis_interval} batches")
    print(f"[Save Schedule] mid videos: every {cfg.train.mid_infer_interval} batches")
    print("[Save Schedule] epoch video: every epoch end")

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
    load_stage1_checkpoint(model, cfg.train.stage1_checkpoint, device)

    set_stage2_trainable(model)
    trainable, total = count_trainable_parameters(model)
    print(f"[Stage2 Trainable] {trainable:,} / {total:,}")

    criterion = build_tracking_loss_from_config(cfg).to(device)
    optimizer = build_stage2_optimizer(model, cfg)
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        base_lr=cfg.train.lr,
        min_lr=cfg.train.min_lr,
        total_epochs=cfg.train.epochs,
        warmup_epochs=cfg.train.warmup_epochs,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=False)
    history = init_empty_history()
    global_start_time = time.time()
    mid_metrics_all = []

    for epoch in range(1, cfg.train.epochs + 1):
        cfg.train.current_phase = "full"

        print("\n" + "=" * 120)
        print(f"[Stage2 Epoch {epoch:03d}/{cfg.train.epochs:03d}] START")
        print("=" * 120)

        epoch_start = time.time()

        train_stats = train_one_epoch_stage2(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            loader=train_loader,
            device=device,
            cfg=cfg,
            epoch=epoch,
            total_epochs=cfg.train.epochs,
            preview_dir=vis_dir,
            ckpt_dir=ckpt_dir,
            history=history,
        )

        mid_metrics_all.extend(train_stats.get("mid_metrics_history", []))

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
        append_history(history, train_stats, val_stats, optimizer)

        epoch_time = time.time() - epoch_start
        total_elapsed = time.time() - global_start_time
        remaining = (total_elapsed / max(epoch, 1)) * (cfg.train.epochs - epoch)

        latest_ckpt = os.path.join(ckpt_dir, "latest.pth")
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            history=history,
            save_path=latest_ckpt,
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
                f"epoch_{epoch:03d}_stage2_valIoU_{val_stats['iou']:.4f}_valLoss_{val_stats['loss']:.4f}.pth",
            ),
        )

        with open(os.path.join(exp_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        with open(os.path.join(exp_dir, "mid_tracking_history.json"), "w", encoding="utf-8") as f:
            json.dump(mid_metrics_all, f, indent=2)

        run_epoch_infer(cfg, latest_ckpt, epoch)

        print("-" * 120)
        print(
            f"[Stage2 Epoch {epoch:03d}/{cfg.train.epochs:03d}] "
            f"Time {format_time(epoch_time)} | "
            f"Total {format_time(total_elapsed)} | "
            f"Remaining {format_time(remaining)}"
        )
        print(
            f"[Train] Loss {train_stats['loss']:.4f} | "
            f"IoU {train_stats['iou']:.4f} | "
            f"ScoreRaw {train_stats['score']:.4f} | "
            f"ScoreTgt {train_stats['score_tgt']:.4f} | "
            f"TGSNGate {train_stats['loss_tgsn_gate']:.4f} | "
            f"TGSNSep {train_stats['loss_tgsn_sep']:.4f} | "
            f"GateSep {train_stats['gate_separation']:.4f} | "
            f"SimSep {train_stats['sim_separation']:.4f}"
        )
        print(
            f"[Valid] Loss {val_stats['loss']:.4f} | "
            f"IoU {val_stats['iou']:.4f} | "
            f"ScoreRaw {val_stats['score']:.4f} | "
            f"ScoreTgt {val_stats['score_tgt']:.4f} | "
            f"TGSNGate {val_stats['loss_tgsn_gate']:.4f} | "
            f"TGSNSep {val_stats['loss_tgsn_sep']:.4f} | "
            f"GateSep {val_stats['gate_separation']:.4f} | "
            f"SimSep {val_stats['sim_separation']:.4f}"
        )
        print(f"[LR tgsn] {optimizer.param_groups[0]['lr']:.6e}")
        print(f"[LR main] {optimizer.param_groups[-1]['lr']:.6e}")
        print("-" * 120)

    print("\nStage 2 training completed.")


if __name__ == "__main__":
    main()
