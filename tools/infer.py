from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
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
    xywh_to_xyxy_np,
)
from utils.bbox_ops import box_xywh_to_xyxy, matched_box_iou
from utils.misc import ensure_dir, get_device


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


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
    return np.array(boxes, dtype=np.float32)


def sanitize_box_xywh(
    box_xywh: np.ndarray,
    img_w: int,
    img_h: int,
    min_size: float = 4.0,
) -> np.ndarray:
    x, y, w, h = box_xywh.astype(np.float32)
    w = max(float(w), min_size)
    h = max(float(h), min_size)
    x = np.clip(x, 0, max(0.0, img_w - w))
    y = np.clip(y, 0, max(0.0, img_h - h))
    return np.array([x, y, w, h], dtype=np.float32)


def draw_frame_result(
    image: Image.Image,
    pred_box_xywh: np.ndarray,
    gt_box_xywh: Optional[np.ndarray],
    frame_id: int,
    score_raw: float,
    final_conf: float,
    update_alpha: float,
    reason: str,
    save_path: str,
) -> None:
    image = ensure_pil_rgb(image)
    import PIL.ImageDraw as ImageDraw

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
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)

    writer.release()


def template_tensor_to_memory_list(template_tensor: torch.Tensor) -> List[torch.Tensor]:
    if template_tensor.dim() != 4:
        raise ValueError(f"template_tensor must be [1,C,H,W], got {list(template_tensor.shape)}")
    return [template_tensor]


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


def load_checkpoint(model, checkpoint_path: str, device: torch.device) -> Optional[int]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        return ckpt.get("epoch", None)
    model.load_state_dict(ckpt, strict=True)
    return None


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

    loaded_epoch = load_checkpoint(model, checkpoint_path, device)
    model.eval()

    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)

    first_img = ensure_pil_rgb(Image.open(image_paths[0]).convert("RGB"))
    first_w, first_h = first_img.size
    init_box_xywh = sanitize_box_xywh(gt_boxes[0].copy(), first_w, first_h)

    template_crop, _ = sample_target(
        first_img,
        init_box_xywh,
        search_area_factor=cfg.data.template_factor,
        output_size=cfg.model.template_size,
    )
    template_crop = ensure_pil_rgb(template_crop)

    template_t = preprocess_crop_to_model_tensor(
        template_crop,
        mean=mean,
        std=std,
        device=device,
    )
    template_memory = template_tensor_to_memory_list(template_t)

    current_box_xywh = init_box_xywh.copy()
    last_good_box_xywh = init_box_xywh.copy()
    h_prev_list = None
    reject_streak = 0
    accept_streak = 0

    pred_boxes_all: List[np.ndarray] = [current_box_xywh.copy()]
    frame_scores: List[float] = [1.0]
    frame_final_confs: List[float] = [1.0]
    reject_flags: List[int] = [0]
    reasons: List[str] = ["init_gt"]
    vis_paths: List[str] = []
    debug_records: List[Dict[str, Any]] = []

    first_vis_path = os.path.join(frame_vis_dir, "00000001.jpg")
    draw_frame_result(
        image=first_img.copy(),
        pred_box_xywh=current_box_xywh,
        gt_box_xywh=gt_boxes[0],
        frame_id=1,
        score_raw=1.0,
        final_conf=1.0,
        update_alpha=1.0,
        reason="init_gt",
        save_path=first_vis_path,
    )
    vis_paths.append(first_vis_path)

    max_templates = int(cfg.data.num_templates)
    keep_initial_template = bool(getattr(cfg.train, "keep_initial_template", True))
    template_update_interval = int(getattr(cfg.test, "template_update_interval", 8))
    template_update_score_threshold = float(getattr(cfg.test, "template_update_score_threshold", 0.55))

    for idx in range(1, len(image_paths)):
        img = ensure_pil_rgb(Image.open(image_paths[idx]).convert("RGB"))
        img_w, img_h = img.size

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

        current_box_xywh = sanitize_box_xywh(step_result.final_box_xywh.copy(), img_w, img_h)
        last_good_box_xywh = sanitize_box_xywh(step_result.last_good_box_xywh_next.copy(), img_w, img_h)
        h_prev_list = step_result.h_prev_list_next
        reject_streak = step_result.reject_streak_next
        accept_streak = step_result.accept_streak_next

        pred_boxes_all.append(current_box_xywh.copy())
        frame_scores.append(float(step_result.pred_score))
        frame_final_confs.append(float(step_result.final_confidence))
        reject_flags.append(1 if step_result.hard_reject or step_result.suspicious else 0)
        reasons.append(step_result.reason)

        if (
            step_result.pred_score >= template_update_score_threshold
            and reject_streak == 0
            and (not step_result.suspicious)
            and template_update_interval > 0
            and (idx % template_update_interval) == 0
        ):
            new_template_crop, _ = sample_target(
                img,
                last_good_box_xywh,
                search_area_factor=cfg.data.template_factor,
                output_size=cfg.model.template_size,
            )
            new_template_crop = ensure_pil_rgb(new_template_crop)
            new_template_t = preprocess_crop_to_model_tensor(
                new_template_crop,
                mean=mean,
                std=std,
                device=device,
            )
            template_memory = update_template_memory(
                template_memory=template_memory,
                new_template=new_template_t,
                max_templates=max_templates,
                keep_initial_template=keep_initial_template,
            )

        gt_box = gt_boxes[idx] if idx < len(gt_boxes) else None
        vis_path = os.path.join(frame_vis_dir, f"{idx + 1:08d}.jpg")
        draw_frame_result(
            image=img.copy(),
            pred_box_xywh=current_box_xywh,
            gt_box_xywh=gt_box,
            frame_id=idx + 1,
            score_raw=float(step_result.pred_score),
            final_conf=float(step_result.final_confidence),
            update_alpha=float(step_result.update_alpha),
            reason=step_result.reason,
            save_path=vis_path,
        )
        vis_paths.append(vis_path)

        debug_records.append(
            {
                "frame_id": idx + 1,
                "pred_score": float(step_result.pred_score),
                "final_confidence": float(step_result.final_confidence),
                "update_alpha": float(step_result.update_alpha),
                "reason": step_result.reason,
                "hard_reject": bool(step_result.hard_reject),
                "suspicious": bool(step_result.suspicious),
                "in_recovery": bool(step_result.in_recovery),
                "center_shift": float(step_result.center_shift),
                "allowed_shift": float(step_result.allowed_shift),
                "scale_change": float(step_result.scale_change),
                "edge_name": step_result.edge_name,
                "motion_penalty": float(step_result.motion_penalty),
                "consistency_penalty": float(step_result.consistency_penalty),
                "adaptive_search_factor": float(step_result.adaptive_search_factor),
                "reject_streak_next": int(step_result.reject_streak_next),
                "accept_streak_next": int(step_result.accept_streak_next),
                "raw_pred_box_xywh": step_result.raw_pred_box_xywh.tolist(),
                "candidate_box_xywh": step_result.candidate_box_xywh.tolist(),
                "final_box_xywh": step_result.final_box_xywh.tolist(),
            }
        )

        print(
            f"[Infer] Frame {idx+1:04d}/{len(image_paths):04d} | "
            f"ScoreRaw {step_result.pred_score:.4f} | "
            f"FinalConf {step_result.final_confidence:.4f} | "
            f"Alpha {step_result.update_alpha:.3f} | "
            f"Reason {step_result.reason} | "
            f"RejectStreak {reject_streak} | "
            f"AcceptStreak {accept_streak}"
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
        "template_update_interval": template_update_interval,
        "template_update_score_threshold": template_update_score_threshold,
        "use_recovery_head": bool(getattr(cfg.model, "use_recovery_head", False)),
        "recovery_score_threshold": float(getattr(cfg.test, "recovery_score_threshold", 0.25)),
        "recovery_use_when_reject_streak": int(getattr(cfg.test, "recovery_use_when_reject_streak", 2)),
    }

    if gt_boxes is not None and len(gt_boxes) == len(pred_boxes_all):
        pred_t = torch.tensor(np.stack(pred_boxes_all), dtype=torch.float32)
        gt_t = torch.tensor(gt_boxes, dtype=torch.float32)
        iou = matched_box_iou(box_xywh_to_xyxy(pred_t), box_xywh_to_xyxy(gt_t)).cpu().numpy()

        mean_iou = float(np.mean(iou))
        last_iou = float(iou[-1])

        num_rejects = int(np.sum(reject_flags))
        max_reject_streak = 0
        cur = 0
        for r in reject_flags:
            if r == 1:
                cur += 1
                max_reject_streak = max(max_reject_streak, cur)
            else:
                cur = 0

        result["mean_iou"] = mean_iou
        result["last_iou"] = last_iou
        result["avg_score"] = float(np.mean(frame_scores))
        result["avg_final_confidence"] = float(np.mean(frame_final_confs))
        result["num_rejects"] = num_rejects
        result["max_reject_streak"] = max_reject_streak

        print(f"[Infer] Mean IoU: {mean_iou:.4f}")
        print(f"[Infer] Last IoU: {last_iou:.4f}")
        print(f"[Infer] Rejects: {num_rejects} | MaxRejectStreak: {max_reject_streak}")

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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint path")
    parser.add_argument("--sequence_dir", type=str, required=True, help="path to one GOT-10K style sequence directory")
    parser.add_argument("--output_subdir", type=str, default="infer", help="subdir under experiment dir")
    parser.add_argument("--fps", type=int, default=15, help="saved video fps")
    parser.add_argument("--no_video", action="store_true", help="disable mp4 saving")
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
        checkpoint_path = os.path.join(exp_dir, "checkpoints", "best_online.pth")
        if not os.path.isfile(checkpoint_path):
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

# 실행 예시
# python tools/infer.py --checkpoint E:/SMTrack_v2/checkpoints/smtrack_sair/checkpoints/best_online.pth --sequence_dir E:/SMTrack_v2/data/GOT10K/train/GOT-10k_Train_000002