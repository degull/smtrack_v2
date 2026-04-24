# tools/infer.py

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
    save_step_debug_json,
)
from utils.misc import ensure_dir, get_device


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def open_image_rgb(path: str) -> Image.Image:
    return ensure_pil_rgb(Image.open(path).convert("RGB"))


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
        f"Frame {frame_id:04d} | "
        f"ScoreRaw={score_raw:.3f} | "
        f"FinalConf={final_conf:.3f} | "
        f"alpha={update_alpha:.3f} | "
        f"{reason}"
    )
    draw.text((5, 5), text, fill=(255, 255, 0))
    image.save(save_path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--sequence_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./results/inference")
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--save_video", action="store_true")
    parser.add_argument("--save_debug_json", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = get_config()

    # --------------------------------------------------
    # Force current validated structure
    # --------------------------------------------------
    cfg.model.use_tgsn = True
    cfg.model.use_sa_assm = False
    cfg.model.use_air = False
    cfg.model.use_tgsn_anchor = True

    device = get_device()

    model = build_smtrack_sair_from_config(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)

    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=False)
        loaded_epoch = ckpt.get("epoch", None)
    else:
        model.load_state_dict(ckpt, strict=False)
        loaded_epoch = None

    model.eval()

    image_paths = list_image_files(args.sequence_dir)
    if len(image_paths) == 0:
        raise RuntimeError(f"No image files found in {args.sequence_dir}")

    gt_path = os.path.join(args.sequence_dir, "groundtruth.txt")
    gt_boxes = load_gt_boxes(gt_path)
    if gt_boxes is None or len(gt_boxes) == 0:
        raise RuntimeError("groundtruth.txt is required for initialization.")

    if args.max_frames is not None:
        image_paths = image_paths[:args.max_frames]
        gt_boxes = gt_boxes[:args.max_frames]

    save_root = os.path.join(args.output_dir, os.path.basename(args.sequence_dir))
    frame_dir = os.path.join(save_root, "frames")
    debug_dir = os.path.join(save_root, "debug")
    ensure_dir(save_root)
    ensure_dir(frame_dir)
    if args.save_debug_json:
        ensure_dir(debug_dir)

    mean = tuple(cfg.data.mean)
    std = tuple(cfg.data.std)
    params = get_tracking_policy_params(cfg)

    # --------------------------------------------------
    # First frame: GT crop template initialization
    # --------------------------------------------------
    first_img = open_image_rgb(image_paths[0])
    first_w, first_h = first_img.size
    init_box_xywh = clip_box_xywh(gt_boxes[0].copy(), first_w, first_h)

    template_crop, _, init_template_crop_info = sample_target(
        first_img,
        init_box_xywh,
        search_area_factor=cfg.data.template_factor,
        output_size=cfg.model.template_size,
    )
    template_t = preprocess_crop_to_model_tensor(template_crop, mean, std, device=device)

    max_templates = int(cfg.data.num_templates)
    template_memory = [template_t.clone() for _ in range(max_templates)]

    current_box_xywh = init_box_xywh.copy()
    last_good_box_xywh = init_box_xywh.copy()
    h_prev_list = None
    reject_streak = 0
    accept_streak = 0

    pred_boxes_all = [current_box_xywh.copy()]
    frame_scores = [1.0]
    frame_final_confs = [1.0]
    reasons = ["init_gt"]

    draw_frame_result(
        image=first_img.copy(),
        pred_box_xywh=current_box_xywh,
        gt_box_xywh=gt_boxes[0],
        frame_id=1,
        score_raw=1.0,
        final_conf=1.0,
        save_path=os.path.join(frame_dir, "00000001.jpg"),
        update_alpha=1.0,
        reason="init_gt",
    )

    if args.save_debug_json:
        init_debug = {
            "frame_id": 1,
            "reason": "init_gt",
            "init_box_xywh": init_box_xywh.tolist(),
            "template_crop_info": init_template_crop_info,
            "template_tensor_shape": list(template_t.shape),
            "template_memory_len": len(template_memory),
            "checkpoint": args.checkpoint,
            "loaded_epoch": loaded_epoch,
        }
        with open(os.path.join(debug_dir, "00000001.json"), "w", encoding="utf-8") as f:
            json.dump(init_debug, f, indent=2)

    # --------------------------------------------------
    # Tracking loop
    # --------------------------------------------------
    for idx in range(1, len(image_paths)):
        img = open_image_rgb(image_paths[idx])

        if len(template_memory) == 1:
            template_input_t = template_memory[0]
        else:
            # [num_templates, 3, H, W] -> [1, num_templates, 3, H, W]
            template_input_t = torch.stack(
                [x.squeeze(0) for x in template_memory], dim=0
            ).unsqueeze(0)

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

        if not step_result.hard_reject and not step_result.suspicious:
            last_good_box_xywh = current_box_xywh.copy()

        h_prev_list = step_result.h_prev_list_next
        reject_streak = step_result.reject_streak_next
        accept_streak = step_result.accept_streak_next

        pred_boxes_all.append(current_box_xywh.copy())
        frame_scores.append(float(step_result.pred_score))
        frame_final_confs.append(float(step_result.final_confidence))
        reasons.append(step_result.reason)

        # --------------------------------------------------
        # Template memory update
        # --------------------------------------------------
        if (
            step_result.pred_score >= params.template_update_score_threshold
            and reject_streak == 0
            and params.template_update_interval > 0
            and (idx % params.template_update_interval) == 0
        ):
            new_template_crop, _, new_crop_info = sample_target(
                img,
                last_good_box_xywh,
                search_area_factor=cfg.data.template_factor,
                output_size=cfg.model.template_size,
            )
            new_template_t = preprocess_crop_to_model_tensor(
                new_template_crop, mean, std, device=device
            )
            template_memory.append(new_template_t)
            if len(template_memory) > max_templates:
                template_memory = template_memory[-max_templates:]

            if args.save_debug_json:
                update_debug = {
                    "frame_id": idx + 1,
                    "template_updated": True,
                    "new_template_crop_info": new_crop_info,
                    "template_memory_len_after_update": len(template_memory),
                }
                with open(
                    os.path.join(debug_dir, f"{idx+1:08d}_template_update.json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(update_debug, f, indent=2)

        draw_frame_result(
            image=img.copy(),
            pred_box_xywh=current_box_xywh,
            gt_box_xywh=gt_boxes[idx] if idx < len(gt_boxes) else None,
            frame_id=idx + 1,
            score_raw=float(step_result.pred_score),
            final_conf=float(step_result.final_confidence),
            save_path=os.path.join(frame_dir, f"{idx+1:08d}.jpg"),
            update_alpha=float(step_result.update_alpha),
            reason=step_result.reason,
        )

        if args.save_debug_json:
            save_step_debug_json(step_result, os.path.join(debug_dir, f"{idx+1:08d}.json"))

        if (idx + 1) % 10 == 0 or (idx + 1) == len(image_paths):
            print(
                f"  Frame {idx+1:04d}/{len(image_paths):04d} | "
                f"Score: {float(step_result.pred_score):.4f} | "
                f"FinalConf: {float(step_result.final_confidence):.4f} | "
                f"Reason: {step_result.reason}"
            )

    result_txt = os.path.join(save_root, "pred_bboxes.txt")
    np.savetxt(result_txt, np.stack(pred_boxes_all), fmt="%.4f", delimiter=",")

    payload = {
        "sequence_dir": args.sequence_dir,
        "checkpoint": args.checkpoint,
        "loaded_epoch": loaded_epoch,
        "num_frames": len(pred_boxes_all),
        "result_txt": result_txt,
        "frame_dir": frame_dir,
        "use_tgsn": cfg.model.use_tgsn,
        "use_sa_assm": cfg.model.use_sa_assm,
        "use_air": cfg.model.use_air,
        "use_tgsn_anchor": getattr(cfg.model, "use_tgsn_anchor", False),
        "tgsn_anchor_gain": getattr(cfg.model, "tgsn_anchor_gain", None),
        "backbone_mix_gain": getattr(cfg.model, "backbone_mix_gain", None),
        "input_residual_gain": getattr(cfg.model, "input_residual_gain", None),
    }

    if args.save_video:
        video_path = os.path.join(save_root, "tracking_result.mp4")
        frame_paths = [os.path.join(frame_dir, f"{i+1:08d}.jpg") for i in range(len(pred_boxes_all))]
        save_video_from_frames(frame_paths, video_path, fps=15)
        payload["video_path"] = video_path

    with open(os.path.join(save_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

# python e:/SMTrack_v2/tools/infer.py --checkpoint E:/SMTrack_v2/checkpoints/smtrack_sair_tgsn_warmup/checkpoints/latest.pth --sequence_dir E:/SMTrack_v2/data/GOT10K/train/GOT-10k_Train_000002 --output_dir E:/SMTrack_v2/results/inference --save_video --save_debug_json
# python e:/SMTrack_v2/tools/infer.py --checkpoint E:/SMTrack_v2/checkpoints/smtrack_sair_tgsn_warmup/checkpoints/epoch_087_valIoU_0.7429_valLoss_1.6287.pth --sequence_dir E:/SMTrack_v2/data/GOT10K/train/GOT-10k_Train_000002 --output_dir E:/SMTrack_v2/results/inference --save_video --save_debug_json