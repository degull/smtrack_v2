# tools/eval_tgsn_only.py

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from configs.default import get_config
from datasets.tracking_dataset import GOT10KTrackingDataset, build_default_bbox_pair_transform
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.misc import ensure_dir, get_device, set_seed

from tools.train import (
    draw_boxes_on_search_image,
    save_tgsn_probe_visualization,
    sanitize_cxcywh_unit,
)


def tensor_mean(x):
    if x is None or not torch.is_tensor(x):
        return 0.0
    return float(x.detach().float().mean().cpu().item())


def update_meter(meters: Dict[str, List[float]], key: str, value: float):
    if key not in meters:
        meters[key] = []
    meters[key].append(float(value))


@torch.no_grad()
def evaluate_split(model, loader, device, cfg, split_name: str, save_dir: str, max_batches: int = 100):
    model.eval()
    cfg.train.current_phase = "tgsn_only"

    split_dir = os.path.join(save_dir, split_name)
    vis_dir = os.path.join(split_dir, "visualizations")
    ensure_dir(split_dir)
    ensure_dir(vis_dir)

    meters: Dict[str, List[float]] = {}

    for batch_idx, batch in enumerate(loader, start=1):
        if batch_idx > max_batches:
            break

        template = batch["template"].to(device).float()
        search = batch["search"].to(device).float()
        template_bbox = batch["template_bbox"].to(device).float()
        search_bbox = batch["search_bbox"].to(device).float()

        outputs = model(
            template=template,
            search=search,
            template_bbox=template_bbox,
            search_bbox=search_bbox,
            template_bbox_seq=None,
            h_prev_list=None,
            return_aux=True,
        )

        tgsn_aux = outputs.get("tgsn_aux", None)
        if tgsn_aux is None:
            continue

        gate_tgt = tensor_mean(tgsn_aux.get("gate_target_mean", None))
        gate_bg = tensor_mean(tgsn_aux.get("gate_bg_mean", None))
        gate_sep = tensor_mean(tgsn_aux.get("gate_separation", None))
        sim_tgt = tensor_mean(tgsn_aux.get("sim_target_mean", None))
        sim_bg = tensor_mean(tgsn_aux.get("sim_bg_mean", None))
        sim_sep = tensor_mean(tgsn_aux.get("sim_separation", None))

        update_meter(meters, "gate_target_mean", gate_tgt)
        update_meter(meters, "gate_bg_mean", gate_bg)
        update_meter(meters, "gate_separation", gate_sep)
        update_meter(meters, "sim_target_mean", sim_tgt)
        update_meter(meters, "sim_bg_mean", sim_bg)
        update_meter(meters, "sim_separation", sim_sep)

        print(
            f"[{split_name}] Batch {batch_idx:04d}/{max_batches:04d} | "
            f"GateTgt {gate_tgt:.4f} | GateBg {gate_bg:.4f} | GateSep {gate_sep:.4f} | "
            f"SimTgt {sim_tgt:.4f} | SimBg {sim_bg:.4f} | SimSep {sim_sep:.4f}"
        )

        if batch_idx <= 20:
            metrics = {
                "split": split_name,
                "batch": batch_idx,
                "gate_target_mean": gate_tgt,
                "gate_bg_mean": gate_bg,
                "gate_separation": gate_sep,
                "sim_target_mean": sim_tgt,
                "sim_bg_mean": sim_bg,
                "sim_separation": sim_sep,
            }

            save_path = os.path.join(vis_dir, f"{split_name}_batch_{batch_idx:04d}.jpg")
            draw_boxes_on_search_image(
                search_tensor=search[0].detach().cpu(),
                gt_box_norm=search_bbox[0].detach().cpu(),
                pred_box_norm=sanitize_cxcywh_unit(outputs["pred_boxes"].detach().cpu())[0],
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=f"{split_name} B{batch_idx:04d}",
                metrics=metrics,
            )

            probe_dir = os.path.join(vis_dir, f"{split_name}_batch_{batch_idx:04d}_probe")
            save_tgsn_probe_visualization(
                outputs=outputs,
                search_tensor=search[0].detach().cpu(),
                gt_box_norm=search_bbox[0].detach().cpu(),
                cfg=cfg,
                save_dir=probe_dir,
                prefix=f"{split_name}_b{batch_idx:04d}",
                extra_metrics=metrics,
            )

    summary = {}
    for k, values in meters.items():
        if len(values) == 0:
            summary[k] = 0.0
        else:
            summary[k] = float(sum(values) / len(values))

    summary["num_batches"] = min(max_batches, len(loader))
    summary["split"] = split_name

    with open(os.path.join(split_dir, "tgsn_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 100)
    print(f"[{split_name}] TGSN Eval Summary")
    print("=" * 100)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"{k}: {v:.6f}")
        else:
            print(f"{k}: {v}")
    print("=" * 100)

    return summary


def load_checkpoint(model, ckpt_path: str, device):
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[Load checkpoint] {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[Loaded] missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("missing sample:", missing[:10])
    if unexpected:
        print("unexpected sample:", unexpected[:10])


def main():
    cfg = get_config()

    cfg.model.use_tgsn = True
    cfg.model.use_sa_assm = False
    cfg.model.use_air = False
    cfg.model.use_tgsn_anchor = True

    cfg.train.current_phase = "tgsn_only"

    ckpt_path = (
        "E:/SMTrack_v2/checkpoints/smtrack_sair_tgsn_only_then_full/checkpoints/"
        "epoch_005_phase_tgsn_only_valIoU_1.0000_valLoss_1.4555.pth"
    )

    cfg.train.batch_size = 4
    cfg.train.num_workers = 2
    cfg.train.prefetch_factor = 2

    # 평가용은 너무 길 필요 없음. 논문 표용이면 500~1000 batches도 가능.
    max_train_batches = 100
    max_val_batches = 100

    set_seed(cfg.train.seed)
    device = get_device()
    print(f"[Device] {device}")

    save_dir = "E:/SMTrack_v2/results/tgsn_only_eval_epoch005"
    ensure_dir(save_dir)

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
        drop_last=False,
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
    load_checkpoint(model, ckpt_path, device)

    train_summary = evaluate_split(
        model=model,
        loader=train_loader,
        device=device,
        cfg=cfg,
        split_name="train",
        save_dir=save_dir,
        max_batches=max_train_batches,
    )

    val_summary = evaluate_split(
        model=model,
        loader=val_loader,
        device=device,
        cfg=cfg,
        split_name="val",
        save_dir=save_dir,
        max_batches=max_val_batches,
    )

    final_summary = {
        "checkpoint": ckpt_path,
        "train": train_summary,
        "val": val_summary,
        "pass_criteria": {
            "gate_separation_min": 0.05,
            "sim_separation_min": 0.30,
        },
        "passed": (
            val_summary["gate_separation"] >= 0.05
            and val_summary["sim_separation"] >= 0.30
        ),
    }

    with open(os.path.join(save_dir, "tgsn_eval_final_summary.json"), "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)

    print("\n" + "#" * 100)
    print("[FINAL TGSN EVAL]")
    print("#" * 100)
    print(f"checkpoint : {ckpt_path}")
    print(f"train GateSep: {train_summary['gate_separation']:.4f}")
    print(f"train SimSep : {train_summary['sim_separation']:.4f}")
    print(f"val GateSep  : {val_summary['gate_separation']:.4f}")
    print(f"val SimSep   : {val_summary['sim_separation']:.4f}")
    print(f"passed       : {final_summary['passed']}")
    print(f"saved to     : {save_dir}")
    print("#" * 100)


if __name__ == "__main__":
    main()