# tools/train_stage2.py

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import torch
from torch.utils.data import DataLoader

# =========================================================
# Project root
# =========================================================

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Debug: if an inplace error remains, this prints the exact source line.
torch.autograd.set_detect_anomaly(True)

from configs.default import get_config
from datasets.tracking_dataset import GOT10KTrackingDataset, build_default_bbox_pair_transform
from losses.tracking_loss import build_tracking_loss_from_config
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.misc import ensure_dir, format_time, get_device, set_seed

from tools.train import (
    WarmupCosineScheduler,
    count_trainable_parameters,
    init_empty_history,
    save_checkpoint,
    train_one_epoch,
    validate_one_epoch,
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
    """
    Stage 2:
      ON  : patch_embed, TGSN, SASM backbone, AIR, box_head
      OFF : SA-ASSM
    """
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
    """TGSN keeps a smaller LR; backbone/AIR/head use main LR."""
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
# Epoch-end inference video
# =========================================================

def run_epoch_infer(cfg, ckpt_path: str, epoch: int):
    if not bool(getattr(cfg.train, "run_epoch_infer", True)):
        return

    sequence_dir = getattr(
        cfg.train,
        "epoch_infer_sequence_dir",
        "E:/SMTrack_v2/data/GOT10K/train/GOT-10k_Train_000002",
    )
    if sequence_dir is None or not os.path.isdir(sequence_dir):
        print(f"[Epoch Infer Skip] invalid sequence_dir: {sequence_dir}")
        return

    output_dir = os.path.join(
        cfg.train.output_dir,
        cfg.train.exp_name,
        "epoch_infer",
        f"epoch_{epoch:03d}",
    )
    os.makedirs(output_dir, exist_ok=True)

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
    print(f"[Epoch Infer] epoch={epoch}")
    print(" ".join(cmd))
    print("=" * 100)
    try:
        subprocess.run(cmd, check=False)
    except Exception as e:
        print(f"[Epoch Infer Warning] failed: {e}")


# =========================================================
# Main
# =========================================================

def main():
    cfg = get_config()

    # Stage 1 TGSN checkpoint
    cfg.train.stage1_checkpoint = (
        "E:/SMTrack_v2/checkpoints/smtrack_sair_tgsn_only_then_full/checkpoints/"
        "epoch_005_phase_tgsn_only_valIoU_1.0000_valLoss_1.4555.pth"
    )

    # Final Stage 2 model: patch_embed -> TGSN -> SASM -> AIR -> box head
    cfg.model.use_tgsn = True
    cfg.model.use_sa_assm = False
    cfg.model.use_air = True
    cfg.model.use_tgsn_anchor = True

    # Preserve TGSN signal early in Stage 2
    cfg.model.tgsn_anchor_gain = 0.80
    cfg.model.backbone_mix_gain = 0.20
    cfg.model.input_residual_gain = 0.10
    cfg.model.use_gate_guided_anchor = True
    cfg.model.anchor_gate_strength = 0.50
    cfg.model.use_anchor_norm_balancing = True

    # AIR stability
    cfg.model.air_prior_floor = 0.10
    cfg.model.air_prior_ceiling = 0.90
    cfg.model.air_prior_smoothing = 0.85
    cfg.model.air_enhance_gain = 0.10
    cfg.model.air_suppress_gain = 0.04
    cfg.model.air_keep_x_ratio = 0.20
    cfg.model.air_ffn_gain = 0.02

    # Force full training from epoch 1
    cfg.train.tgsn_only_epochs = 0
    cfg.train.current_phase = "full"

    # Stage 2 setup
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

    # Mid-epoch visualization interval: handled in tools/train.py patched function.
    cfg.train.mid_vis_interval = 500

    # Epoch-end infer video
    cfg.train.run_epoch_infer = True
    cfg.train.epoch_infer_sequence_dir = "E:/SMTrack_v2/data/GOT10K/train/GOT-10k_Train_000002"

    # Online rollout / drift-safe training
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

    # Keep TGSN supervision during Stage 2 but weaker than Stage 1.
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

    for epoch in range(1, cfg.train.epochs + 1):
        cfg.train.current_phase = "full"

        print("\n" + "=" * 120)
        print(f"[Stage2 Epoch {epoch:03d}/{cfg.train.epochs:03d}] START")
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
