# tools/infer.py

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional, Tuple, Dict, Any

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from configs.default import get_config
from datasets.transforms import build_eval_transforms
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.bbox_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy, matched_box_iou
from utils.misc import ensure_dir, get_device


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# =========================================================
# RGB-safe image utils
# =========================================================
def ensure_pil_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def open_image_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


# =========================================================
# IO utils
# =========================================================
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


def pil_to_cv2(img: Image.Image) -> np.ndarray:
    img = ensure_pil_rgb(img)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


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
        if frame.shape[0] != h or frame.shape[1] != w:
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)

    writer.release()


# =========================================================
# Box / crop utils
# =========================================================
def clip_box_xyxy_np(box: np.ndarray, w: int, h: int) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    x1 = np.clip(x1, 0, w - 1)
    y1 = np.clip(y1, 0, h - 1)
    x2 = np.clip(x2, 0, w - 1)
    y2 = np.clip(y2, 0, h - 1)

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    return np.array([x1, y1, x2, y2], dtype=np.float32)


def xywh_to_xyxy_np(box: np.ndarray) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_xywh_np(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


def cxcywh_norm_to_xyxy_pixel(box_cxcywh: torch.Tensor, size: int) -> np.ndarray:
    box_xyxy = box_cxcywh_to_xyxy(box_cxcywh.unsqueeze(0)).squeeze(0) * size
    return box_xyxy.detach().cpu().numpy().astype(np.float32)


def sample_target(
    image: Image.Image,
    bbox_xywh: np.ndarray,
    search_area_factor: float,
    output_size: int,
) -> Tuple[Image.Image, Dict[str, float]]:
    """
    Same crop logic as dataset, but returns only crop + crop info.
    RGB-safe version.
    """
    image = ensure_pil_rgb(image)

    img_w, img_h = image.size
    x, y, w, h = bbox_xywh.astype(np.float32)

    cx = x + 0.5 * w
    cy = y + 0.5 * h

    crop_size = float(np.sqrt(max(w * h, 1.0)) * search_area_factor)
    crop_size = max(crop_size, 2.0)

    x1 = cx - crop_size / 2.0
    y1 = cy - crop_size / 2.0
    x2 = cx + crop_size / 2.0
    y2 = cy + crop_size / 2.0

    left_pad = int(max(0.0, -x1))
    top_pad = int(max(0.0, -y1))
    right_pad = int(max(0.0, x2 - img_w))
    bottom_pad = int(max(0.0, y2 - img_h))

    if left_pad > 0 or top_pad > 0 or right_pad > 0 or bottom_pad > 0:
        img_np = np.array(image, dtype=np.uint8)

        # safety: guarantee HWC 3-channel
        if img_np.ndim == 2:
            img_np = np.stack([img_np, img_np, img_np], axis=-1)
        elif img_np.ndim == 3 and img_np.shape[2] == 4:
            img_np = img_np[:, :, :3]
        elif img_np.ndim == 3 and img_np.shape[2] == 1:
            img_np = np.repeat(img_np, 3, axis=2)

        avg_chans = tuple(np.mean(img_np, axis=(0, 1)).astype(np.uint8).tolist())

        padded = np.zeros(
            (img_h + top_pad + bottom_pad, img_w + left_pad + right_pad, 3),
            dtype=np.uint8,
        )
        padded[:] = avg_chans
        padded[top_pad:top_pad + img_h, left_pad:left_pad + img_w] = img_np
        image_pad = Image.fromarray(padded, mode="RGB")
    else:
        image_pad = image

    x1_pad = x1 + left_pad
    y1_pad = y1 + top_pad
    x2_pad = x2 + left_pad
    y2_pad = y2 + top_pad

    crop = image_pad.crop(
        (
            int(round(x1_pad)),
            int(round(y1_pad)),
            int(round(x2_pad)),
            int(round(y2_pad)),
        )
    )
    crop = ensure_pil_rgb(crop)
    crop = crop.resize((output_size, output_size), Image.BILINEAR)

    crop_info = {
        "crop_x1": float(x1),
        "crop_y1": float(y1),
        "crop_x2": float(x2),
        "crop_y2": float(y2),
        "crop_size": float(crop_size),
        "left_pad": float(left_pad),
        "top_pad": float(top_pad),
        "right_pad": float(right_pad),
        "bottom_pad": float(bottom_pad),
        "orig_w": float(img_w),
        "orig_h": float(img_h),
    }
    return crop, crop_info


def map_pred_box_to_original(
    pred_box_norm_cxcywh: torch.Tensor,
    crop_info: dict,
    crop_size_out: int,
) -> np.ndarray:
    """
    Map predicted normalized cxcywh in crop space back to original image xywh.
    """
    pred_crop_xyxy = cxcywh_norm_to_xyxy_pixel(pred_box_norm_cxcywh, crop_size_out)

    crop_x1 = crop_info["crop_x1"]
    crop_y1 = crop_info["crop_y1"]
    crop_x2 = crop_info["crop_x2"]
    crop_y2 = crop_info["crop_y2"]
    orig_w = int(crop_info["orig_w"])
    orig_h = int(crop_info["orig_h"])

    crop_w = max(crop_x2 - crop_x1, 1e-6)
    crop_h = max(crop_y2 - crop_y1, 1e-6)

    scale_x = crop_w / crop_size_out
    scale_y = crop_h / crop_size_out

    x1 = crop_x1 + pred_crop_xyxy[0] * scale_x
    y1 = crop_y1 + pred_crop_xyxy[1] * scale_y
    x2 = crop_x1 + pred_crop_xyxy[2] * scale_x
    y2 = crop_y1 + pred_crop_xyxy[3] * scale_y

    box_xyxy = clip_box_xyxy_np(
        np.array([x1, y1, x2, y2], dtype=np.float32),
        orig_w,
        orig_h,
    )
    return xyxy_to_xywh_np(box_xyxy)


# =========================================================
# Visualization
# =========================================================
def draw_frame_result(
    image: Image.Image,
    pred_box_xywh: np.ndarray,
    gt_box_xywh: Optional[np.ndarray],
    frame_id: int,
    score: float,
    save_path: str,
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
        iou = matched_box_iou(
            box_xywh_to_xyxy(pred_t),
            box_xywh_to_xyxy(gt_t),
        )[0].item()
        text = f"Frame {frame_id:04d} | Score={score:.3f} | IoU={iou:.3f}"
    else:
        text = f"Frame {frame_id:04d} | Score={score:.3f}"

    draw.text((5, 5), text, fill=(255, 255, 0))
    image.save(save_path)


# =========================================================
# Inference
# =========================================================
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
        raise RuntimeError("groundtruth.txt is required for initializing first template in current infer code.")

    eval_tf = build_eval_transforms(cfg)

    # load checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        loaded_epoch = ckpt.get("epoch", None)
    else:
        model.load_state_dict(ckpt, strict=True)
        loaded_epoch = None

    model.eval()

    # initialization from first frame GT
    first_img = open_image_rgb(image_paths[0])
    init_box_xywh = gt_boxes[0].copy()

    template_crop, _ = sample_target(
        first_img,
        init_box_xywh,
        search_area_factor=cfg.data.template_factor,
        output_size=cfg.model.template_size,
    )

    h_prev_list = None
    current_template_crop = ensure_pil_rgb(template_crop)
    current_box_xywh = init_box_xywh.copy()

    pred_boxes_all = [current_box_xywh.copy()]
    pred_scores_all = [1.0]
    vis_paths = []

    # visualize first frame
    first_vis_path = os.path.join(frame_vis_dir, "00000001.jpg")
    draw_frame_result(
        image=first_img.copy(),
        pred_box_xywh=current_box_xywh,
        gt_box_xywh=gt_boxes[0] if gt_boxes is not None and len(gt_boxes) > 0 else None,
        frame_id=1,
        score=1.0,
        save_path=first_vis_path,
    )
    vis_paths.append(first_vis_path)

    # subsequent frames
    for idx in range(1, len(image_paths)):
        img = open_image_rgb(image_paths[idx])

        search_crop, crop_info = sample_target(
            img,
            current_box_xywh,
            search_area_factor=cfg.data.search_factor,
            output_size=cfg.model.search_size,
        )

        current_template_crop = ensure_pil_rgb(current_template_crop)
        search_crop = ensure_pil_rgb(search_crop)

        template_t, search_t = eval_tf(current_template_crop, search_crop)
        template_t = template_t.unsqueeze(0).to(device)
        search_t = search_t.unsqueeze(0).to(device)

        outputs = model(
            template=template_t,
            search=search_t,
            h_prev_list=h_prev_list,
            return_aux=False,
        )

        pred_box_norm = outputs["pred_boxes"][0]
        pred_score = outputs["pred_scores"][0].sigmoid().item()
        h_prev_list = outputs["h_next_list"]

        pred_box_xywh = map_pred_box_to_original(
            pred_box_norm_cxcywh=pred_box_norm,
            crop_info=crop_info,
            crop_size_out=cfg.model.search_size,
        )

        pred_boxes_all.append(pred_box_xywh.copy())
        pred_scores_all.append(pred_score)

        # template update
        if (idx % cfg.test.template_update_interval) == 0:
            current_template_crop, _ = sample_target(
                img,
                pred_box_xywh,
                search_area_factor=cfg.data.template_factor,
                output_size=cfg.model.template_size,
            )
            current_template_crop = ensure_pil_rgb(current_template_crop)

        current_box_xywh = pred_box_xywh.copy()

        gt_box = None
        if gt_boxes is not None and idx < len(gt_boxes):
            gt_box = gt_boxes[idx]

        vis_path = os.path.join(frame_vis_dir, f"{idx+1:08d}.jpg")
        draw_frame_result(
            image=img.copy(),
            pred_box_xywh=pred_box_xywh,
            gt_box_xywh=gt_box,
            frame_id=idx + 1,
            score=pred_score,
            save_path=vis_path,
        )
        vis_paths.append(vis_path)

        print(
            f"[Infer] Frame {idx+1:04d}/{len(image_paths):04d} | "
            f"Score {pred_score:.4f} | "
            f"PredBox {pred_box_xywh.tolist()}"
        )

    # save txt results
    result_txt = os.path.join(save_dir, "pred_bboxes.txt")
    with open(result_txt, "w", encoding="utf-8") as f:
        for box in pred_boxes_all:
            f.write(",".join([f"{float(v):.4f}" for v in box.tolist()]) + "\n")

    # metrics if GT exists
    result = {
        "sequence_dir": seq_dir,
        "checkpoint": checkpoint_path,
        "loaded_epoch": loaded_epoch,
        "num_frames": len(image_paths),
        "result_txt": result_txt,
    }

    if gt_boxes is not None and len(gt_boxes) == len(pred_boxes_all):
        pred_t = torch.tensor(np.stack(pred_boxes_all), dtype=torch.float32)
        gt_t = torch.tensor(gt_boxes, dtype=torch.float32)
        iou = matched_box_iou(box_xywh_to_xyxy(pred_t), box_xywh_to_xyxy(gt_t))
        mean_iou = iou.mean().item()
        result["mean_iou"] = mean_iou
        print(f"[Infer] Mean IoU: {mean_iou:.4f}")

    # save video
    if save_video:
        video_path = os.path.join(save_dir, "tracking_result.mp4")
        save_video_from_frames(vis_paths, video_path, fps=fps)
        result["video_path"] = video_path

    result_json = os.path.join(save_dir, "infer_result.json")
    with open(result_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"[Saved] {result_txt}")
    print(f"[Saved] {result_json}")
    if save_video:
        print(f"[Saved] {result['video_path']}")

    return result


# =========================================================
# Args / Main
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="checkpoint path, default=best.pth",
    )
    parser.add_argument(
        "--sequence_dir",
        type=str,
        required=True,
        help="path to one GOT-10K style sequence directory",
    )
    parser.add_argument(
        "--output_subdir",
        type=str,
        default="infer",
        help="subdir under experiment dir",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="saved video fps",
    )
    parser.add_argument(
        "--no_video",
        action="store_true",
        help="disable mp4 saving",
    )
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

"""
python e:/SMTrack_v2/tools/infer.py --sequence_dir E:/SMTrack_v2/data/GOT10K/test/GOT-10k_Test_000001
"""