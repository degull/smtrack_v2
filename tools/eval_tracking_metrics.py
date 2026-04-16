from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
from PIL import Image

from configs.default import get_config
from models.smtrack_sair import build_smtrack_sair_from_config
from tools.tracking_step import (
    ensure_pil_rgb,
    preprocess_crop_to_model_tensor,
    sample_target,
    tracking_step,
    get_tracking_policy_params,
)
from utils.bbox_ops import box_xywh_to_xyxy, matched_box_iou
from utils.misc import ensure_dir, get_device

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def list_sequence_dirs(split_dir: str) -> List[str]:
    return sorted(
        [
            d for d in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, d))
        ]
    )


def list_image_files(seq_dir: str) -> List[str]:
    files: List[str] = []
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
    return np.asarray(boxes, dtype=np.float32)


def compute_iou_xywh(box1: np.ndarray, box2: np.ndarray) -> float:
    b1 = torch.tensor(box1, dtype=torch.float32).unsqueeze(0)
    b2 = torch.tensor(box2, dtype=torch.float32).unsqueeze(0)
    iou = matched_box_iou(box_xywh_to_xyxy(b1), box_xywh_to_xyxy(b2))[0].item()
    return float(iou)


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> Optional[int]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        return ckpt.get("epoch", None)
    model.load_state_dict(ckpt, strict=True)
    return None


class OnlineTracker:
    def __init__(self, model: torch.nn.Module, cfg, device: torch.device) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device

        self.mean = tuple(cfg.data.mean)
        self.std = tuple(cfg.data.std)
        self.params = get_tracking_policy_params(cfg)

        self.max_templates = int(cfg.data.num_templates)
        self.template_memory: List[torch.Tensor] = []
        self.current_box_xywh: Optional[np.ndarray] = None
        self.h_prev_list = None
        self.reject_streak = 0
        self.accept_streak = 0

    def initialize(self, image: Image.Image, init_box_xywh: np.ndarray) -> None:
        image = ensure_pil_rgb(image)
        template_crop, _ = sample_target(
            image,
            init_box_xywh,
            search_area_factor=self.cfg.data.template_factor,
            output_size=self.cfg.model.template_size,
        )
        template_t = preprocess_crop_to_model_tensor(
            template_crop,
            self.mean,
            self.std,
            device=self.device,
        )

        self.template_memory = [template_t.clone() for _ in range(self.max_templates)]
        self.current_box_xywh = init_box_xywh.astype(np.float32).copy()
        self.h_prev_list = None
        self.reject_streak = 0
        self.accept_streak = 0

    @torch.no_grad()
    def track(self, image: Image.Image) -> Dict[str, Any]:
        if self.current_box_xywh is None:
            raise RuntimeError("Tracker is not initialized.")

        image = ensure_pil_rgb(image)

        if len(self.template_memory) == 1:
            template_input_t = self.template_memory[0]
        else:
            template_input_t = torch.stack([x.squeeze(0) for x in self.template_memory], dim=0).unsqueeze(0)

        step_result = tracking_step(
            model=self.model,
            template_input_t=template_input_t.to(self.device),
            image=image,
            current_box_xywh=self.current_box_xywh,
            h_prev_list=self.h_prev_list,
            cfg=self.cfg,
            device=self.device,
            reject_streak=self.reject_streak,
            accept_streak=self.accept_streak,
        )

        self.current_box_xywh = step_result.final_box_xywh.copy()
        self.h_prev_list = step_result.h_prev_list_next
        self.reject_streak = step_result.reject_streak_next
        self.accept_streak = step_result.accept_streak_next

        if (
            step_result.pred_score >= float(self.params.template_update_score_threshold)
            and self.reject_streak == 0
            and int(self.params.template_update_interval) > 0
            and (self.accept_streak % int(self.params.template_update_interval) == 0)
        ):
            new_template_crop, _ = sample_target(
                image,
                self.current_box_xywh,
                search_area_factor=self.cfg.data.template_factor,
                output_size=self.cfg.model.template_size,
            )
            new_template_t = preprocess_crop_to_model_tensor(
                new_template_crop,
                self.mean,
                self.std,
                device=self.device,
            )
            self.template_memory.append(new_template_t)
            if len(self.template_memory) > self.max_templates:
                self.template_memory = self.template_memory[-self.max_templates:]

        return {
            "pred_box_xywh": self.current_box_xywh.copy(),
            "pred_score": float(step_result.pred_score),
            "final_confidence": float(step_result.final_confidence),
            "hard_reject": bool(step_result.hard_reject),
            "reason": step_result.reason,
            "update_alpha": float(step_result.update_alpha),
        }


@torch.no_grad()
def evaluate(
    cfg,
    checkpoint_path: str,
    split: str = "val",
    max_sequences: Optional[int] = None,
    output_subdir: str = "eval_tracking_metrics",
) -> Dict[str, Any]:
    device = get_device()
    model = build_smtrack_sair_from_config(cfg).to(device)
    loaded_epoch = load_checkpoint(model, checkpoint_path, device)
    model.eval()

    split_name = cfg.data.val_split if split == "val" else cfg.data.test_split
    split_dir = os.path.join(cfg.data.data_root, split_name)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Split dir not found: {split_dir}")

    seqs = list_sequence_dirs(split_dir)
    if max_sequences is not None:
        seqs = seqs[:max_sequences]

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    save_root = os.path.join(exp_dir, output_subdir, split_name)
    result_dir = os.path.join(save_root, "results")
    ensure_dir(save_root)
    ensure_dir(result_dir)

    print(f"[Device] {device}")
    print(f"[Checkpoint] {checkpoint_path}")
    print(f"[Loaded Epoch] {loaded_epoch}")
    print(f"[Split Dir] {split_dir}")
    print(f"[Sequences] {len(seqs)}")

    all_ious: List[float] = []
    seq_summaries: List[Dict[str, Any]] = []

    for seq_idx, seq in enumerate(seqs, start=1):
        seq_dir = os.path.join(split_dir, seq)
        img_paths = list_image_files(seq_dir)
        gt_path = os.path.join(seq_dir, "groundtruth.txt")
        gt_boxes = load_gt_boxes(gt_path)

        if len(img_paths) == 0 or gt_boxes is None or len(gt_boxes) == 0:
            print(f"[Skip] {seq} | missing images or groundtruth")
            continue

        num_frames = min(len(img_paths), len(gt_boxes))
        if num_frames < 2:
            print(f"[Skip] {seq} | too few frames")
            continue

        img_paths = img_paths[:num_frames]
        gt_boxes = gt_boxes[:num_frames]

        tracker = OnlineTracker(model=model, cfg=cfg, device=device)
        first_img = ensure_pil_rgb(Image.open(img_paths[0]).convert("RGB"))
        tracker.initialize(first_img, gt_boxes[0])

        seq_ious: List[float] = []
        seq_scores: List[float] = []
        seq_final_confs: List[float] = []
        reject_count = 0
        reasons: List[str] = ["init_gt"]

        pred_boxes_for_save = [gt_boxes[0].copy()]

        for f in range(1, num_frames):
            img = ensure_pil_rgb(Image.open(img_paths[f]).convert("RGB"))
            result = tracker.track(img)

            pred_box = result["pred_box_xywh"]
            iou_val = compute_iou_xywh(pred_box, gt_boxes[f])

            pred_boxes_for_save.append(pred_box.copy())
            seq_ious.append(iou_val)
            all_ious.append(iou_val)
            seq_scores.append(result["pred_score"])
            seq_final_confs.append(result["final_confidence"])
            reject_count += int(result["hard_reject"])
            reasons.append(result["reason"])

        AO = float(np.mean(seq_ious)) if len(seq_ious) > 0 else 0.0
        SR05 = float(np.mean(np.array(seq_ious) >= 0.5)) if len(seq_ious) > 0 else 0.0
        SR075 = float(np.mean(np.array(seq_ious) >= 0.75)) if len(seq_ious) > 0 else 0.0
        avg_score = float(np.mean(seq_scores)) if len(seq_scores) > 0 else 0.0
        avg_final_conf = float(np.mean(seq_final_confs)) if len(seq_final_confs) > 0 else 0.0

        seq_summary = {
            "sequence": seq,
            "AO": AO,
            "SR05": SR05,
            "SR075": SR075,
            "Frames": int(num_frames),
            "avg_score": avg_score,
            "avg_final_confidence": avg_final_conf,
            "reject_count": int(reject_count),
            "final_reason": reasons[-1],
        }
        seq_summaries.append(seq_summary)

        np.savetxt(
            os.path.join(result_dir, f"{seq}.txt"),
            np.stack(pred_boxes_for_save),
            fmt="%.4f",
            delimiter=",",
        )

        with open(os.path.join(result_dir, f"{seq}.json"), "w", encoding="utf-8") as f:
            json.dump(seq_summary, f, indent=2)

        print(
            f"[{seq_idx:04d}/{len(seqs):04d}] {seq} | "
            f"AO={AO:.4f} | SR0.5={SR05:.4f} | SR0.75={SR075:.4f} | "
            f"Score={avg_score:.4f} | FinalConf={avg_final_conf:.4f} | Rejects={reject_count}"
        )

    final_ao = float(np.mean(all_ious)) if len(all_ious) > 0 else 0.0
    final_sr05 = float(np.mean(np.array(all_ious) >= 0.5)) if len(all_ious) > 0 else 0.0
    final_sr075 = float(np.mean(np.array(all_ious) >= 0.75)) if len(all_ious) > 0 else 0.0

    summary = {
        "checkpoint": checkpoint_path,
        "loaded_epoch": loaded_epoch,
        "split": split_name,
        "AO": final_ao,
        "SR0.5": final_sr05,
        "SR0.75": final_sr075,
        "num_sequences": len(seq_summaries),
    }

    print("=" * 80)
    print("FINAL")
    for k, v in summary.items():
        print(f"{k}: {v}")

    with open(os.path.join(save_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint path")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument("--output_subdir", type=str, default="eval_tracking_metrics")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = get_config()

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    checkpoint_path = args.checkpoint.strip()
    if checkpoint_path == "":
        checkpoint_path = os.path.join(exp_dir, "checkpoints", "best_online.pth")
        if not os.path.isfile(checkpoint_path):
            checkpoint_path = os.path.join(exp_dir, "checkpoints", "best.pth")

    evaluate(
        cfg=cfg,
        checkpoint_path=checkpoint_path,
        split=args.split,
        max_sequences=args.max_sequences,
        output_subdir=args.output_subdir,
    )


if __name__ == "__main__":
    main()

# python tools/eval_tracking_metrics.py --checkpoint E:/SMTrack_v2/checkpoints/smtrack_sair/checkpoints/best_online.pth --split val

"""
AO: 0.3027394860379915
SR0.5: 0.2554856676429635
SR0.75: 0.07519085802083833
num_sequences: 180
"""