# tools/eval_tracking_metrics.py

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from configs.default import get_config
from datasets.tracking_dataset import ensure_pil_rgb, sample_target, clip_box_xywh
from models.smtrack_sair import build_smtrack_sair_from_config
from tools.tracking_step import (
    preprocess_crop_to_model_tensor,
    tracking_step,
    get_tracking_policy_params,
    xywh_to_xyxy_np,
    compute_iou_xywh,
    save_step_debug_json,
)
from utils.misc import ensure_dir


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def list_sequence_dirs(split_dir: str) -> List[str]:
    return sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])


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
        iou = compute_iou_xywh(pred_box_xywh, gt_box_xywh)
        text = (
            f"Frame {frame_id:04d} | ScoreRaw={score_raw:.3f} | "
            f"FinalConf={final_conf:.3f} | IoU={iou:.3f} | "
            f"alpha={update_alpha:.3f} | {reason}"
        )
    else:
        text = (
            f"Frame {frame_id:04d} | ScoreRaw={score_raw:.3f} | "
            f"FinalConf={final_conf:.3f} | alpha={update_alpha:.3f} | {reason}"
        )

    draw.text((5, 5), text, fill=(255, 255, 0))
    image.save(save_path)


class Tracker:
    def __init__(self, cfg, ckpt: str, device: torch.device):
        self.device = device
        self.cfg = cfg
        self.model = build_smtrack_sair_from_config(cfg).to(device)
        self.model.eval()

        ckpt_data = torch.load(ckpt, map_location="cpu")
        if isinstance(ckpt_data, dict) and "model" in ckpt_data:
            state_dict = ckpt_data["model"]
        else:
            state_dict = ckpt_data
        self.model.load_state_dict(state_dict, strict=False)

        self.mean = tuple(cfg.data.mean)
        self.std = tuple(cfg.data.std)
        self.num_templates = int(cfg.data.num_templates)
        self.params = get_tracking_policy_params(cfg)

        self.template_memory: List[torch.Tensor] = []
        self.current_box_xywh: Optional[np.ndarray] = None
        self.last_good_box_xywh: Optional[np.ndarray] = None
        self.h_prev_list = None
        self.reject_streak = 0
        self.accept_streak = 0

    def initialize(self, img: Image.Image, box_xywh: np.ndarray) -> Dict[str, Any]:
        img = ensure_pil_rgb(img)
        img_w, img_h = img.size
        init_box_xywh = clip_box_xywh(box_xywh.copy(), img_w, img_h)

        template_crop, _, crop_info = sample_target(
            img,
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

        self.template_memory = [template_t.clone() for _ in range(self.num_templates)]
        self.current_box_xywh = init_box_xywh.copy()
        self.last_good_box_xywh = init_box_xywh.copy()
        self.h_prev_list = None
        self.reject_streak = 0
        self.accept_streak = 0

        return {
            "init_box_xywh": init_box_xywh.tolist(),
            "template_crop_info": crop_info,
            "template_tensor_shape": list(template_t.shape),
            "template_memory_len": len(self.template_memory),
        }

    def make_template_tensor(self) -> torch.Tensor:
        if len(self.template_memory) == 0:
            raise RuntimeError("template_memory is empty")
        if len(self.template_memory) == 1:
            return self.template_memory[0]
        return torch.stack([x.squeeze(0) for x in self.template_memory], dim=0).unsqueeze(0)

    @torch.no_grad()
    def track(self, img: Image.Image) -> Any:
        if self.current_box_xywh is None:
            raise RuntimeError("Tracker is not initialized")

        step_result = tracking_step(
            model=self.model,
            template_input_t=self.make_template_tensor().to(self.device),
            image=img,
            current_box_xywh=self.current_box_xywh,
            h_prev_list=self.h_prev_list,
            cfg=self.cfg,
            device=self.device,
            reject_streak=self.reject_streak,
            accept_streak=self.accept_streak,
            last_good_box_xywh=self.last_good_box_xywh,
        )

        self.current_box_xywh = step_result.final_box_xywh.copy()
        if not step_result.hard_reject and not step_result.suspicious:
            self.last_good_box_xywh = self.current_box_xywh.copy()

        self.h_prev_list = step_result.h_prev_list_next
        self.reject_streak = step_result.reject_streak_next
        self.accept_streak = step_result.accept_streak_next

        # template update
        if (
            step_result.pred_score >= self.params.template_update_score_threshold
            and self.reject_streak == 0
            and self.params.template_update_interval > 0
        ):
            new_template_crop, _, _ = sample_target(
                img,
                self.last_good_box_xywh,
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
            if len(self.template_memory) > self.num_templates:
                self.template_memory = self.template_memory[-self.num_templates:]

        return step_result


def evaluate(cfg, ckpt: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tracker = Tracker(cfg, ckpt, device)

    split_dir = os.path.join(cfg.data.data_root, cfg.data.val_split)
    seqs = list_sequence_dirs(split_dir)

    save_root = os.path.join(cfg.test.save_dir, "eval_val")
    result_dir = os.path.join(save_root, "results")
    vis_dir = os.path.join(save_root, "vis")
    debug_dir = os.path.join(save_root, "debug")
    ensure_dir(save_root)
    ensure_dir(result_dir)
    ensure_dir(vis_dir)
    ensure_dir(debug_dir)

    ao_all = []
    sr05_all = []
    sr075_all = []

    for seq_name in seqs:
        seq_dir = os.path.join(split_dir, seq_name)
        image_paths = list_image_files(seq_dir)
        gt_boxes = load_gt_boxes(os.path.join(seq_dir, "groundtruth.txt"))

        if len(image_paths) == 0 or gt_boxes is None or len(gt_boxes) == 0:
            continue

        first_img = ensure_pil_rgb(Image.open(image_paths[0]).convert("RGB"))
        init_debug = tracker.initialize(first_img, gt_boxes[0])

        seq_vis_dir = os.path.join(vis_dir, seq_name)
        seq_debug_dir = os.path.join(debug_dir, seq_name)
        ensure_dir(seq_vis_dir)
        ensure_dir(seq_debug_dir)

        with open(os.path.join(seq_debug_dir, "00000001_init.json"), "w", encoding="utf-8") as f:
            json.dump(init_debug, f, indent=2)

        pred_boxes = [tracker.current_box_xywh.copy()]
        frame_scores = [1.0]
        frame_final_confs = [1.0]
        reasons = ["init_gt"]

        draw_frame_result(
            image=first_img.copy(),
            pred_box_xywh=tracker.current_box_xywh,
            gt_box_xywh=gt_boxes[0],
            frame_id=1,
            score_raw=1.0,
            final_conf=1.0,
            save_path=os.path.join(seq_vis_dir, "00000001.jpg"),
            update_alpha=1.0,
            reason="init_gt",
        )

        for idx in range(1, len(image_paths)):
            img = ensure_pil_rgb(Image.open(image_paths[idx]).convert("RGB"))
            step_result = tracker.track(img)

            pred_boxes.append(tracker.current_box_xywh.copy())
            frame_scores.append(float(step_result.pred_score))
            frame_final_confs.append(float(step_result.final_confidence))
            reasons.append(step_result.reason)

            draw_frame_result(
                image=img.copy(),
                pred_box_xywh=tracker.current_box_xywh,
                gt_box_xywh=gt_boxes[idx] if idx < len(gt_boxes) else None,
                frame_id=idx + 1,
                score_raw=float(step_result.pred_score),
                final_conf=float(step_result.final_confidence),
                save_path=os.path.join(seq_vis_dir, f"{idx+1:08d}.jpg"),
                update_alpha=float(step_result.update_alpha),
                reason=step_result.reason,
            )
            save_step_debug_json(step_result, os.path.join(seq_debug_dir, f"{idx+1:08d}.json"))

        n = min(len(pred_boxes), len(gt_boxes))
        ious = [compute_iou_xywh(pred_boxes[i], gt_boxes[i]) for i in range(n)]

        ao = float(np.mean(ious)) if len(ious) > 0 else 0.0
        sr05 = float(np.mean(np.array(ious) >= 0.5)) if len(ious) > 0 else 0.0
        sr075 = float(np.mean(np.array(ious) >= 0.75)) if len(ious) > 0 else 0.0

        ao_all.append(ao)
        sr05_all.append(sr05)
        sr075_all.append(sr075)

        payload = {
            "sequence_name": seq_name,
            "num_frames": n,
            "ao": ao,
            "sr0.5": sr05,
            "sr0.75": sr075,
            "avg_score": float(np.mean(frame_scores)),
            "avg_final_confidence": float(np.mean(frame_final_confs)),
            "final_reason": reasons[-1] if len(reasons) > 0 else "",
        }

        with open(os.path.join(result_dir, f"{seq_name}.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        print(f"[{seq_name}] AO={ao:.4f} | SR0.5={sr05:.4f} | SR0.75={sr075:.4f} | Frames={n}")

    summary = {
        "num_sequences": len(ao_all),
        "AO": float(np.mean(ao_all)) if len(ao_all) > 0 else 0.0,
        "SR0.5": float(np.mean(sr05_all)) if len(sr05_all) > 0 else 0.0,
        "SR0.75": float(np.mean(sr075_all)) if len(sr075_all) > 0 else 0.0,
    }

    with open(os.path.join(save_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print("[Evaluation Summary]")
    print(json.dumps(summary, indent=2))
    print("=" * 80)


if __name__ == "__main__":
    cfg = get_config()
    ckpt = os.path.join(cfg.train.output_dir, cfg.train.exp_name, "smtrack_sair_tgsn_warmup_1", "latest.pth")
    evaluate(cfg, ckpt)