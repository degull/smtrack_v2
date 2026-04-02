# infer.py
import os
import sys
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.smtrack import SMTrack, MODEL_CONFIGS
from utils.memory import HiddenStateMemory
from utils.bbox import decode_box_from_map


def read_image(path: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.array(img)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def read_gt(path: str) -> np.ndarray:
    boxes = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip().replace("\t", ",")
            if not s:
                continue
            parts = [p for p in s.split(",") if p != ""]
            x, y, w, h = map(float, parts[:4])
            boxes.append([x, y, w, h])
    return np.array(boxes, dtype=np.float32)


def xywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_xywh(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


def clip_box_xyxy(box: np.ndarray, image_w: int, image_h: int) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    x1 = np.clip(x1, 0, image_w - 1)
    y1 = np.clip(y1, 0, image_h - 1)
    x2 = np.clip(x2, x1 + 1, image_w)
    y2 = np.clip(y2, y1 + 1, image_h)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def crop_and_resize_with_params(
    image: torch.Tensor,
    box_xyxy: np.ndarray,
    area_factor: float,
    out_size: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    image: [3, H, W]
    box_xyxy: original image coords
    return:
        patch: [3, out_size, out_size]
        crop_params: crop rectangle in original image coord system before padding
    """
    _, H, W = image.shape

    x1, y1, x2, y2 = box_xyxy.astype(np.float32)
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    cx = x1 + bw * 0.5
    cy = y1 + bh * 0.5

    crop_w = max(2.0, bw * area_factor)
    crop_h = max(2.0, bh * area_factor)

    crop_x1 = cx - crop_w * 0.5
    crop_y1 = cy - crop_h * 0.5
    crop_x2 = cx + crop_w * 0.5
    crop_y2 = cy + crop_h * 0.5

    x1i = int(np.floor(crop_x1))
    y1i = int(np.floor(crop_y1))
    x2i = int(np.ceil(crop_x2))
    y2i = int(np.ceil(crop_y2))

    pad_l = max(0, -x1i)
    pad_t = max(0, -y1i)
    pad_r = max(0, x2i - W)
    pad_b = max(0, y2i - H)

    if pad_l > 0 or pad_t > 0 or pad_r > 0 or pad_b > 0:
        image = F.pad(image, (pad_l, pad_r, pad_t, pad_b), mode="replicate")

    x1i_pad = x1i + pad_l
    x2i_pad = x2i + pad_l
    y1i_pad = y1i + pad_t
    y2i_pad = y2i + pad_t

    patch = image[:, y1i_pad:y2i_pad, x1i_pad:x2i_pad]
    patch = F.interpolate(
        patch.unsqueeze(0),
        size=(out_size, out_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)

    crop_params = {
        "crop_x1": float(crop_x1),
        "crop_y1": float(crop_y1),
        "crop_w": float(crop_w),
        "crop_h": float(crop_h),
    }
    return patch, crop_params


def map_box_back_to_image(
    pred_box_norm_xyxy: np.ndarray,
    crop_params: Dict[str, float],
    image_w: int,
    image_h: int,
) -> np.ndarray:
    """
    pred_box_norm_xyxy: [4] in [0,1] within crop
    return: xyxy in original image coords
    """
    x1n, y1n, x2n, y2n = pred_box_norm_xyxy.astype(np.float32)

    crop_x1 = crop_params["crop_x1"]
    crop_y1 = crop_params["crop_y1"]
    crop_w = crop_params["crop_w"]
    crop_h = crop_params["crop_h"]

    x1 = crop_x1 + x1n * crop_w
    y1 = crop_y1 + y1n * crop_h
    x2 = crop_x1 + x2n * crop_w
    y2 = crop_y1 + y2n * crop_h

    box = np.array([x1, y1, x2, y2], dtype=np.float32)
    box = clip_box_xyxy(box, image_w, image_h)
    return box


def get_sequence_dir(root_dir: str, split: str, sequence_name: Optional[str]) -> Path:
    split_dir = Path(root_dir) / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split dir not found: {split_dir}")

    if sequence_name is None:
        candidates = sorted([p for p in split_dir.iterdir() if p.is_dir()])
        if len(candidates) == 0:
            raise RuntimeError(f"No sequences found in {split_dir}")
        return candidates[0]

    seq_dir = split_dir / sequence_name
    if not seq_dir.exists():
        raise FileNotFoundError(f"Sequence not found: {seq_dir}")
    return seq_dir


def load_checkpoint(model: SMTrack, ckpt_path: str, device: str) -> Dict:
    ckpt = torch.load(ckpt_path, map_location=device)

    if "model_state_dict" in ckpt:
        incompatible = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    else:
        incompatible = model.load_state_dict(ckpt, strict=False)

    print(f"[infer.py] loaded checkpoint: {ckpt_path}")
    if isinstance(ckpt, dict):
        print(f"[infer.py] checkpoint keys: {list(ckpt.keys())[:8]}")

    if hasattr(incompatible, "missing_keys") and len(incompatible.missing_keys) > 0:
        print(f"[infer.py] warning: missing keys ({len(incompatible.missing_keys)}):")
        for k in incompatible.missing_keys[:20]:
            print("   ", k)

    if hasattr(incompatible, "unexpected_keys") and len(incompatible.unexpected_keys) > 0:
        print(f"[infer.py] warning: unexpected keys ({len(incompatible.unexpected_keys)}):")
        for k in incompatible.unexpected_keys[:20]:
            print("   ", k)

    return ckpt


def draw_box_on_image(
    image_path: str,
    pred_box_xyxy: np.ndarray,
    gt_box_xyxy: Optional[np.ndarray],
    save_path: str,
) -> None:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    px1, py1, px2, py2 = pred_box_xyxy.tolist()
    draw.rectangle([px1, py1, px2, py2], outline=(255, 0, 0), width=3)

    if gt_box_xyxy is not None:
        gx1, gy1, gx2, gy2 = gt_box_xyxy.tolist()
        draw.rectangle([gx1, gy1, gx2, gy2], outline=(0, 255, 0), width=2)

    img.save(save_path)


def box_iou_xyxy(box1: np.ndarray, box2: np.ndarray) -> float:
    x11, y11, x12, y12 = box1.astype(np.float32)
    x21, y21, x22, y22 = box2.astype(np.float32)

    inter_x1 = max(x11, x21)
    inter_y1 = max(y11, y21)
    inter_x2 = min(x12, x22)
    inter_y2 = min(y12, y22)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area1 = max(0.0, x12 - x11) * max(0.0, y12 - y11)
    area2 = max(0.0, x22 - x21) * max(0.0, y22 - y21)
    union = area1 + area2 - inter

    if union <= 0:
        return 0.0
    return float(inter / union)


def center_error(box1: np.ndarray, box2: np.ndarray) -> float:
    x11, y11, x12, y12 = box1.astype(np.float32)
    x21, y21, x22, y22 = box2.astype(np.float32)

    c1x = (x11 + x12) * 0.5
    c1y = (y11 + y12) * 0.5
    c2x = (x21 + x22) * 0.5
    c2y = (y21 + y22) * 0.5

    return float(np.sqrt((c1x - c2x) ** 2 + (c1y - c2y) ** 2))


def normalized_center_error(box1: np.ndarray, box2: np.ndarray) -> float:
    err = center_error(box1, box2)
    x1, y1, x2, y2 = box2.astype(np.float32)
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    norm = np.sqrt(w * h)
    return float(err / norm)


def _safe_metric_value(metrics: Optional[Dict[str, Any]], key: str, default: float = 0.0) -> float:
    if metrics is None:
        return default
    value = metrics.get(key, default)
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def summarize_state_metrics(state_metrics_list: List[Dict[str, Any]]) -> Dict[str, float]:
    if len(state_metrics_list) == 0:
        return {
            "reliability_mean": 0.0,
            "inconsistency_mean": 0.0,
            "delta_corr_norm_mean": 0.0,
            "state_change_norm_mean": 0.0,
        }

    rel = [_safe_metric_value(m, "reliability_mean") for m in state_metrics_list]
    inc = [_safe_metric_value(m, "inconsistency_mean") for m in state_metrics_list]
    corr = [_safe_metric_value(m, "delta_corr_norm_mean") for m in state_metrics_list]
    change = [_safe_metric_value(m, "state_change_norm_mean") for m in state_metrics_list]

    return {
        "reliability_mean": float(np.mean(rel)),
        "inconsistency_mean": float(np.mean(inc)),
        "delta_corr_norm_mean": float(np.mean(corr)),
        "state_change_norm_mean": float(np.mean(change)),
    }


def compute_tracking_metrics(
    pred_boxes_xyxy: List[np.ndarray],
    gt_boxes_xywh: Optional[np.ndarray],
    exclude_first_frame: bool = True,
) -> Optional[Dict[str, float]]:
    if gt_boxes_xywh is None or len(gt_boxes_xywh) == 0:
        return None

    num_frames = min(len(pred_boxes_xyxy), len(gt_boxes_xywh))
    if num_frames == 0:
        return None

    start_idx = 1 if exclude_first_frame else 0
    if num_frames <= start_idx:
        return None

    ious = []
    center_errors = []
    norm_center_errors = []

    for i in range(start_idx, num_frames):
        pred = pred_boxes_xyxy[i].astype(np.float32)
        gt = xywh_to_xyxy(gt_boxes_xywh[i]).astype(np.float32)

        ious.append(box_iou_xyxy(pred, gt))
        center_errors.append(center_error(pred, gt))
        norm_center_errors.append(normalized_center_error(pred, gt))

    if len(ious) == 0:
        return None

    ious = np.array(ious, dtype=np.float32)
    center_errors = np.array(center_errors, dtype=np.float32)
    norm_center_errors = np.array(norm_center_errors, dtype=np.float32)

    ao = float(np.mean(ious))
    sr50 = float(np.mean(ious >= 0.50))
    sr75 = float(np.mean(ious >= 0.75))
    p = float(np.mean(center_errors <= 20.0))
    pnorm = float(np.mean(norm_center_errors <= 0.50))

    success_thresholds = np.linspace(0.0, 1.0, 101)
    success_curve = np.array([np.mean(ious >= t) for t in success_thresholds], dtype=np.float32)
    auc = float(np.mean(success_curve))

    precision_thresholds = np.arange(0, 51, 1)
    precision_curve = np.array([np.mean(center_errors <= t) for t in precision_thresholds], dtype=np.float32)

    norm_precision_thresholds = np.linspace(0.0, 0.5, 51)
    norm_precision_curve = np.array(
        [np.mean(norm_center_errors <= t) for t in norm_precision_thresholds],
        dtype=np.float32,
    )

    metrics = {
        "exclude_first_frame": bool(exclude_first_frame),
        "num_total_frames": int(num_frames),
        "num_eval_frames": int(len(ious)),
        "AO": ao,
        "SR50": sr50,
        "SR75": sr75,
        "AUC": auc,
        "P": p,
        "Pnorm": pnorm,
        "mean_center_error": float(np.mean(center_errors)),
        "mean_norm_center_error": float(np.mean(norm_center_errors)),
        "success_curve_thresholds": success_thresholds.tolist(),
        "success_curve": success_curve.tolist(),
        "precision_curve_thresholds": precision_thresholds.tolist(),
        "precision_curve": precision_curve.tolist(),
        "norm_precision_curve_thresholds": norm_precision_thresholds.tolist(),
        "norm_precision_curve": norm_precision_curve.tolist(),
    }
    return metrics


def save_metrics_json(metrics: Dict, save_path: str) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[infer.py] metrics saved to: {save_path}")


@torch.no_grad()
def run_sequence_tracking(
    model: SMTrack,
    seq_dir: Path,
    device: str,
    variant: str,
    update_interval: int = 20,
    memory_max_size: int = 50,
    memory_sample_size: int = 10,
    save_vis_dir: Optional[Path] = None,
) -> Tuple[List[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    cfg = MODEL_CONFIGS[variant]

    frame_paths = sorted(seq_dir.glob("*.jpg"))
    if len(frame_paths) == 0:
        frame_paths = sorted(seq_dir.glob("*.png"))
    if len(frame_paths) == 0:
        raise RuntimeError(f"No frames found in {seq_dir}")

    gt_path = seq_dir / "groundtruth.txt"
    gt_boxes_xywh = read_gt(str(gt_path)) if gt_path.exists() else None

    first_image = read_image(str(frame_paths[0]))
    _, H0, W0 = first_image.shape

    if gt_boxes_xywh is None or len(gt_boxes_xywh) == 0:
        raise RuntimeError("이 infer.py는 첫 frame GT가 필요합니다.")

    init_box_xyxy = xywh_to_xyxy(gt_boxes_xywh[0])
    init_box_xyxy = clip_box_xyxy(init_box_xyxy, W0, H0)

    template_patch, _ = crop_and_resize_with_params(
        first_image,
        init_box_xyxy,
        area_factor=cfg["template_area_factor"],
        out_size=cfg["template_size"],
    )

    template_patch = template_patch.unsqueeze(0).to(device)
    template_states = model.scan_template_states(template_patch)
    init_state_metrics = template_states.get("state_metrics", {})

    memory = HiddenStateMemory(
        max_size=memory_max_size,
        sample_size=memory_sample_size,
    )
    memory.append(frame_idx=1, state_dict=template_states)

    print("[infer.py] initial template scanned.")
    print("[infer.py] sequence:", seq_dir.name)
    print("[infer.py] num_frames:", len(frame_paths))
    print("[infer.py] first block state shape:", template_states["hf"][0].shape)
    if len(init_state_metrics) > 0:
        print(
            f"[infer.py] init_state "
            f"rel={_safe_metric_value(init_state_metrics, 'reliability_mean'):.3f} "
            f"inc={_safe_metric_value(init_state_metrics, 'inconsistency_mean'):.3f} "
            f"corr={_safe_metric_value(init_state_metrics, 'delta_corr_norm_mean'):.3f}"
        )

    results_xyxy: List[np.ndarray] = []
    prev_box_xyxy = init_box_xyxy.copy()
    results_xyxy.append(prev_box_xyxy.copy())

    frame_state_metrics: List[Dict[str, float]] = []
    template_update_state_metrics: List[Dict[str, float]] = []

    if len(init_state_metrics) > 0:
        template_update_state_metrics.append({
            "frame_idx": 1,
            "reliability_mean": _safe_metric_value(init_state_metrics, "reliability_mean"),
            "inconsistency_mean": _safe_metric_value(init_state_metrics, "inconsistency_mean"),
            "delta_corr_norm_mean": _safe_metric_value(init_state_metrics, "delta_corr_norm_mean"),
            "state_change_norm_mean": _safe_metric_value(init_state_metrics, "state_change_norm_mean"),
        })

    if save_vis_dir is not None:
        save_vis_dir.mkdir(parents=True, exist_ok=True)
        gt0 = xywh_to_xyxy(gt_boxes_xywh[0]) if gt_boxes_xywh is not None else None
        draw_box_on_image(
            image_path=str(frame_paths[0]),
            pred_box_xyxy=prev_box_xyxy,
            gt_box_xyxy=gt0,
            save_path=str(save_vis_dir / f"{1:06d}.jpg"),
        )

    for frame_idx in range(2, len(frame_paths) + 1):
        image = read_image(str(frame_paths[frame_idx - 1]))
        _, H, W = image.shape

        search_patch, crop_params = crop_and_resize_with_params(
            image,
            prev_box_xyxy,
            area_factor=cfg["search_area_factor"],
            out_size=cfg["search_size"],
        )

        search_patch = search_patch.unsqueeze(0).to(device)
        prev_states = memory.sample_average()

        out = model.forward_infer(search_patch, prev_states)
        state_metrics = out.get("state_metrics", {})

        pred_box_norm = decode_box_from_map(
            out["cls_map"],
            out["off_map"],
            out["size_map"],
        )[0].detach().cpu().numpy()

        pred_box_xyxy = map_box_back_to_image(
            pred_box_norm_xyxy=pred_box_norm,
            crop_params=crop_params,
            image_w=W,
            image_h=H,
        )

        prev_box_xyxy = pred_box_xyxy.copy()
        results_xyxy.append(prev_box_xyxy.copy())

        frame_rel = _safe_metric_value(state_metrics, "reliability_mean")
        frame_inc = _safe_metric_value(state_metrics, "inconsistency_mean")
        frame_corr = _safe_metric_value(state_metrics, "delta_corr_norm_mean")
        frame_change = _safe_metric_value(state_metrics, "state_change_norm_mean")

        frame_state_metrics.append({
            "frame_idx": frame_idx,
            "reliability_mean": frame_rel,
            "inconsistency_mean": frame_inc,
            "delta_corr_norm_mean": frame_corr,
            "state_change_norm_mean": frame_change,
        })

        gt_xyxy = None
        iou_value = None
        if gt_boxes_xywh is not None and frame_idx - 1 < len(gt_boxes_xywh):
            gt_xyxy = xywh_to_xyxy(gt_boxes_xywh[frame_idx - 1])
            iou_value = box_iou_xyxy(pred_box_xyxy, gt_xyxy)

        if iou_value is None:
            print(
                f"[infer.py] frame={frame_idx:04d}/{len(frame_paths):04d} "
                f"pred_xyxy={np.round(pred_box_xyxy, 2)} "
                f"rel={frame_rel:.3f} inc={frame_inc:.3f} corr={frame_corr:.3f}"
            )
        else:
            print(
                f"[infer.py] frame={frame_idx:04d}/{len(frame_paths):04d} "
                f"pred_xyxy={np.round(pred_box_xyxy, 2)} "
                f"iou={iou_value:.4f} "
                f"rel={frame_rel:.3f} inc={frame_inc:.3f} corr={frame_corr:.3f}"
            )

        if save_vis_dir is not None and (frame_idx <= 20 or frame_idx % 20 == 0):
            draw_box_on_image(
                image_path=str(frame_paths[frame_idx - 1]),
                pred_box_xyxy=pred_box_xyxy,
                gt_box_xyxy=gt_xyxy,
                save_path=str(save_vis_dir / f"{frame_idx:06d}.jpg"),
            )

        if frame_idx % update_interval == 0:
            new_template_patch, _ = crop_and_resize_with_params(
                image,
                prev_box_xyxy,
                area_factor=cfg["template_area_factor"],
                out_size=cfg["template_size"],
            )
            new_template_patch = new_template_patch.unsqueeze(0).to(device)

            updated_states = model.scan_template_states(new_template_patch)
            updated_state_metrics = updated_states.get("state_metrics", {})

            memory.append(frame_idx=frame_idx, state_dict=updated_states)

            update_rel = _safe_metric_value(updated_state_metrics, "reliability_mean")
            update_inc = _safe_metric_value(updated_state_metrics, "inconsistency_mean")
            update_corr = _safe_metric_value(updated_state_metrics, "delta_corr_norm_mean")
            update_change = _safe_metric_value(updated_state_metrics, "state_change_norm_mean")

            template_update_state_metrics.append({
                "frame_idx": frame_idx,
                "reliability_mean": update_rel,
                "inconsistency_mean": update_inc,
                "delta_corr_norm_mean": update_corr,
                "state_change_norm_mean": update_change,
            })

            print(
                f"[infer.py] template updated at frame={frame_idx}, "
                f"memory_len={len(memory)} "
                f"rel={update_rel:.3f} inc={update_inc:.3f} corr={update_corr:.3f}"
            )

    state_summary = summarize_state_metrics(frame_state_metrics)
    template_update_summary = summarize_state_metrics(template_update_state_metrics)

    diagnostics = {
        "frame_state_metrics": frame_state_metrics,
        "template_update_state_metrics": template_update_state_metrics,
        "state_summary": state_summary,
        "template_update_state_summary": template_update_summary,
    }

    return results_xyxy, gt_boxes_xywh, diagnostics


def save_results_txt(results_xyxy: List[np.ndarray], save_path: str) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        for box_xyxy in results_xyxy:
            x, y, w, h = xyxy_to_xywh(box_xyxy).tolist()
            f.write(f"{x:.4f},{y:.4f},{w:.4f},{h:.4f}\n")

    print(f"[infer.py] results saved to: {save_path}")


def main():
    # --------------------------------
    # config
    # --------------------------------
    variant = "SMTrack-M256"
    root_dir = r"E:\SMTrack\data\GOT10K"
    split = "test"   # train / val / test
    sequence_name = None  # None이면 첫 번째 시퀀스
    ckpt_path = r"E:\SMTrack\checkpoints\best.pth"

    save_root = Path(r"E:\SMTrack\infer_results")
    save_vis = True
    update_interval = 20
    memory_max_size = 50
    memory_sample_size = 10
    exclude_first_frame_in_metrics = True

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --------------------------------
    # model
    # --------------------------------
    model = SMTrack(variant=variant, num_templates=4).to(device)
    model.eval()

    if os.path.isfile(ckpt_path):
        load_checkpoint(model, ckpt_path, device)
    else:
        print(f"[infer.py] checkpoint not found, using random weights: {ckpt_path}")

    # --------------------------------
    # sequence
    # --------------------------------
    seq_dir = get_sequence_dir(root_dir, split, sequence_name)
    out_dir = save_root / split / seq_dir.name
    vis_dir = out_dir / "vis" if save_vis else None
    result_txt = out_dir / "pred_boxes.txt"
    metrics_json = out_dir / "metrics.json"

    print("=" * 80)
    print("[infer.py] start inference")
    print(f"[infer.py] device: {device}")
    print(f"[infer.py] variant: {variant}")
    print(f"[infer.py] split: {split}")
    print(f"[infer.py] sequence: {seq_dir.name}")
    print(f"[infer.py] checkpoint: {ckpt_path}")
    print(f"[infer.py] save_root: {save_root}")
    print(f"[infer.py] exclude_first_frame_in_metrics: {exclude_first_frame_in_metrics}")
    print("=" * 80)

    results_xyxy, gt_boxes_xywh, diagnostics = run_sequence_tracking(
        model=model,
        seq_dir=seq_dir,
        device=device,
        variant=variant,
        update_interval=update_interval,
        memory_max_size=memory_max_size,
        memory_sample_size=memory_sample_size,
        save_vis_dir=vis_dir,
    )

    save_results_txt(results_xyxy, str(result_txt))

    metrics = compute_tracking_metrics(
        results_xyxy,
        gt_boxes_xywh,
        exclude_first_frame=exclude_first_frame_in_metrics,
    )

    if metrics is None:
        metrics = {}

    metrics["state_diagnostics"] = diagnostics

    save_metrics_json(metrics, str(metrics_json))

    if len(metrics) > 0 and "AO" in metrics:
        print("=" * 80)
        print("[infer.py] tracking performance")
        print(f"[infer.py] AO    : {metrics['AO']:.4f}")
        print(f"[infer.py] SR50  : {metrics['SR50']:.4f}")
        print(f"[infer.py] SR75  : {metrics['SR75']:.4f}")
        print(f"[infer.py] AUC   : {metrics['AUC']:.4f}")
        print(f"[infer.py] P     : {metrics['P']:.4f}")
        print(f"[infer.py] Pnorm : {metrics['Pnorm']:.4f}")
        print(f"[infer.py] mean_center_error      : {metrics['mean_center_error']:.4f}")
        print(f"[infer.py] mean_norm_center_error : {metrics['mean_norm_center_error']:.4f}")
        print(f"[infer.py] num_total_frames       : {metrics['num_total_frames']}")
        print(f"[infer.py] num_eval_frames        : {metrics['num_eval_frames']}")
        print("=" * 80)
    else:
        print("[infer.py] GT가 없어서 성능 지표 계산은 건너뜁니다.")

    state_summary = diagnostics.get("state_summary", {})
    template_update_state_summary = diagnostics.get("template_update_state_summary", {})

    print("=" * 80)
    print("[infer.py] state diagnostics summary")
    print(f"[infer.py] frame_rel_mean   : {state_summary.get('reliability_mean', 0.0):.4f}")
    print(f"[infer.py] frame_inc_mean   : {state_summary.get('inconsistency_mean', 0.0):.4f}")
    print(f"[infer.py] frame_corr_mean  : {state_summary.get('delta_corr_norm_mean', 0.0):.4f}")
    print(f"[infer.py] frame_change_mean: {state_summary.get('state_change_norm_mean', 0.0):.4f}")
    print(f"[infer.py] tmpl_rel_mean    : {template_update_state_summary.get('reliability_mean', 0.0):.4f}")
    print(f"[infer.py] tmpl_inc_mean    : {template_update_state_summary.get('inconsistency_mean', 0.0):.4f}")
    print(f"[infer.py] tmpl_corr_mean   : {template_update_state_summary.get('delta_corr_norm_mean', 0.0):.4f}")
    print(f"[infer.py] tmpl_change_mean : {template_update_state_summary.get('state_change_norm_mean', 0.0):.4f}")
    print("=" * 80)

    print("=" * 80)
    print("[infer.py] inference finished")
    print(f"[infer.py] total predicted frames: {len(results_xyxy)}")
    print(f"[infer.py] result txt: {result_txt}")
    print(f"[infer.py] metrics json: {metrics_json}")
    if vis_dir is not None:
        print(f"[infer.py] vis dir: {vis_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()