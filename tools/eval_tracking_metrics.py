# tools/eval_tracking_metrics.py

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
from PIL import Image, ImageDraw

from configs.default import get_config
from models.smtrack_sair import build_smtrack_sair_from_config


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# =========================================================
# RGB-safe utils
# =========================================================
def ensure_pil_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def open_image_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def image_to_numpy_rgb(img: Image.Image) -> np.ndarray:
    img = ensure_pil_rgb(img)
    arr = np.array(img, dtype=np.uint8)

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 4:
        arr = arr[:, :, :3]

    return arr


# =========================================================
# Basic utils
# =========================================================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    img = ensure_pil_rgb(img)
    arr = np.array(img, dtype=np.float32) / 255.0

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 4:
        arr = arr[:, :, :3]

    arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr)


def normalize_tensor(
    x: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x - mean_t) / std_t


def load_text_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def load_bbox_txt(path: str) -> np.ndarray:
    lines = load_text_lines(path)
    bboxes = []
    for line in lines:
        line = line.replace("\t", ",").replace(" ", ",")
        parts = [p for p in line.split(",") if p != ""]
        if len(parts) < 4:
            raise ValueError(f"Invalid bbox line in {path}: {line}")
        x, y, w, h = map(float, parts[:4])
        bboxes.append([x, y, w, h])
    return np.array(bboxes, dtype=np.float32)


def list_image_files(seq_dir: str) -> List[str]:
    files = []
    for name in sorted(os.listdir(seq_dir)):
        if name.lower().endswith(IMG_EXTS):
            files.append(os.path.join(seq_dir, name))
    return files


def is_finite_box_xywh(box: np.ndarray, min_size: float = 1.0) -> bool:
    if not isinstance(box, np.ndarray):
        box = np.array(box, dtype=np.float32)
    if box.shape[0] != 4:
        return False
    if not np.isfinite(box).all():
        return False
    x, y, w, h = box.astype(np.float32)
    if w < min_size or h < min_size:
        return False
    return True


def make_center_fallback_box(img_w: int, img_h: int, scale: float = 0.2) -> np.ndarray:
    fallback_w = max(16.0, img_w * scale)
    fallback_h = max(16.0, img_h * scale)
    fallback_x = max(0.0, (img_w - fallback_w) * 0.5)
    fallback_y = max(0.0, (img_h - fallback_h) * 0.5)
    return np.array([fallback_x, fallback_y, fallback_w, fallback_h], dtype=np.float32)


def clip_box_xywh(box: np.ndarray, img_w: int, img_h: int, min_size: float = 2.0) -> np.ndarray:
    if not isinstance(box, np.ndarray):
        box = np.array(box, dtype=np.float32)

    if box.shape[0] != 4 or not np.isfinite(box).all():
        return make_center_fallback_box(img_w, img_h)

    x, y, w, h = box.astype(np.float32)

    w = max(float(w), min_size)
    h = max(float(h), min_size)

    x1 = np.clip(x, 0.0, max(0.0, img_w - 1.0))
    y1 = np.clip(y, 0.0, max(0.0, img_h - 1.0))
    x2 = np.clip(x + w, x1 + min_size, max(x1 + min_size, float(img_w)))
    y2 = np.clip(y + h, y1 + min_size, max(y1 + min_size, float(img_h)))

    w_new = max(x2 - x1, min_size)
    h_new = max(y2 - y1, min_size)

    if x1 + w_new > img_w:
        x1 = max(0.0, img_w - w_new)
    if y1 + h_new > img_h:
        y1 = max(0.0, img_h - h_new)

    return np.array([x1, y1, w_new, h_new], dtype=np.float32)


def xywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_xywh(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


def bbox_iou_xywh(box1: np.ndarray, box2: np.ndarray) -> float:
    if not is_finite_box_xywh(box1) or not is_finite_box_xywh(box2):
        return 0.0

    a = xywh_to_xyxy(box1)
    b = xywh_to_xyxy(box2)

    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[2], b[2])
    yB = min(a[3], b[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter = inter_w * inter_h

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def compute_tracking_metrics(ious: Sequence[float]) -> Dict[str, float]:
    if len(ious) == 0:
        return {"AO": 0.0, "SR0.5": 0.0, "SR0.75": 0.0}

    arr = np.array(ious, dtype=np.float32)
    ao = float(arr.mean())
    sr05 = float((arr >= 0.5).mean())
    sr075 = float((arr >= 0.75).mean())
    return {"AO": ao, "SR0.5": sr05, "SR0.75": sr075}


# =========================================================
# Crop utils
# =========================================================
def _crop_with_padding(
    image: Image.Image,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> Tuple[Image.Image, int, int, int, int, float, float, float, float]:
    image = ensure_pil_rgb(image)
    img_w, img_h = image.size

    vals = np.array([x1, y1, x2, y2], dtype=np.float32)
    if not np.isfinite(vals).all():
        cx = img_w * 0.5
        cy = img_h * 0.5
        size = max(16.0, min(img_w, img_h) * 0.2)
        x1 = cx - size * 0.5
        y1 = cy - size * 0.5
        x2 = cx + size * 0.5
        y2 = cy + size * 0.5

    left_pad = int(max(0.0, math.ceil(-x1)))
    top_pad = int(max(0.0, math.ceil(-y1)))
    right_pad = int(max(0.0, math.ceil(x2 - img_w)))
    bottom_pad = int(max(0.0, math.ceil(y2 - img_h)))

    if left_pad > 0 or top_pad > 0 or right_pad > 0 or bottom_pad > 0:
        img_np = image_to_numpy_rgb(image)

        avg_chans = tuple(np.mean(img_np, axis=(0, 1)).astype(np.uint8).tolist())
        padded = np.zeros(
            (
                img_h + top_pad + bottom_pad,
                img_w + left_pad + right_pad,
                3,
            ),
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

    return crop, left_pad, top_pad, right_pad, bottom_pad, x1_pad, y1_pad, x2_pad, y2_pad


def sample_target_for_inference(
    image: Image.Image,
    bbox_xywh: np.ndarray,
    area_factor: float,
    output_size: int,
) -> Tuple[Image.Image, Dict[str, float]]:
    image = ensure_pil_rgb(image)
    img_w, img_h = image.size

    if not is_finite_box_xywh(bbox_xywh, min_size=2.0):
        bbox_xywh = make_center_fallback_box(img_w, img_h)

    bbox_xywh = clip_box_xywh(bbox_xywh, img_w, img_h, min_size=2.0)

    x, y, w, h = bbox_xywh.astype(np.float32)
    cx = x + 0.5 * w
    cy = y + 0.5 * h

    crop_size = float(np.sqrt(max(w * h, 1.0)) * area_factor)
    crop_size = max(crop_size, 2.0)

    x1 = cx - crop_size / 2.0
    y1 = cy - crop_size / 2.0
    x2 = cx + crop_size / 2.0
    y2 = cy + crop_size / 2.0

    crop, left_pad, top_pad, right_pad, bottom_pad, x1_pad, y1_pad, x2_pad, y2_pad = _crop_with_padding(
        image, x1, y1, x2, y2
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
        "x1_pad": float(x1_pad),
        "y1_pad": float(y1_pad),
        "x2_pad": float(x2_pad),
        "y2_pad": float(y2_pad),
    }
    return crop, crop_info


def map_box_from_crop_to_image(
    pred_box_norm_cxcywh: np.ndarray,
    crop_info: Dict[str, float],
    output_size: int,
    image_w: int,
    image_h: int,
) -> np.ndarray:
    if not np.isfinite(pred_box_norm_cxcywh).all():
        return make_center_fallback_box(image_w, image_h)

    cx_n, cy_n, w_n, h_n = pred_box_norm_cxcywh.astype(np.float32)

    cx_n = float(np.clip(cx_n, 0.0, 1.0))
    cy_n = float(np.clip(cy_n, 0.0, 1.0))
    w_n = float(np.clip(w_n, 1e-4, 1.0))
    h_n = float(np.clip(h_n, 1e-4, 1.0))

    crop_w = max(crop_info["x2_pad"] - crop_info["x1_pad"], 1e-6)
    crop_h = max(crop_info["y2_pad"] - crop_info["y1_pad"], 1e-6)

    cx_crop = cx_n * output_size
    cy_crop = cy_n * output_size
    w_crop = w_n * output_size
    h_crop = h_n * output_size

    scale_x = crop_w / float(output_size)
    scale_y = crop_h / float(output_size)

    x1_img_pad = (cx_crop - 0.5 * w_crop) * scale_x + crop_info["x1_pad"]
    y1_img_pad = (cy_crop - 0.5 * h_crop) * scale_y + crop_info["y1_pad"]
    x2_img_pad = (cx_crop + 0.5 * w_crop) * scale_x + crop_info["x1_pad"]
    y2_img_pad = (cy_crop + 0.5 * h_crop) * scale_y + crop_info["y1_pad"]

    x1 = x1_img_pad - crop_info["left_pad"]
    y1 = y1_img_pad - crop_info["top_pad"]
    x2 = x2_img_pad - crop_info["left_pad"]
    y2 = y2_img_pad - crop_info["top_pad"]

    box_xywh = xyxy_to_xywh(np.array([x1, y1, x2, y2], dtype=np.float32))
    box_xywh = clip_box_xywh(box_xywh, image_w, image_h, min_size=2.0)
    return box_xywh


# =========================================================
# Sequence loader
# =========================================================
@dataclass
class SequenceData:
    name: str
    image_paths: List[str]
    gt_boxes: np.ndarray


def build_sequence_list(split_dir: str) -> List[SequenceData]:
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    seq_names = sorted(
        [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
    )

    sequences: List[SequenceData] = []
    for seq_name in seq_names:
        seq_dir = os.path.join(split_dir, seq_name)
        image_paths = list_image_files(seq_dir)
        gt_path = os.path.join(seq_dir, "groundtruth.txt")

        if len(image_paths) == 0:
            continue
        if not os.path.isfile(gt_path):
            continue

        gt = load_bbox_txt(gt_path)
        num_frames = min(len(image_paths), len(gt))
        if num_frames < 2:
            continue

        sequences.append(
            SequenceData(
                name=seq_name,
                image_paths=image_paths[:num_frames],
                gt_boxes=gt[:num_frames],
            )
        )
    return sequences


# =========================================================
# Tracker
# =========================================================
class SMTrackEvaluator:
    def __init__(self, cfg, checkpoint_path: str, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device

        self.model = build_smtrack_sair_from_config(cfg).to(device)
        self.model.eval()

        self.mean = tuple(cfg.data.mean)
        self.std = tuple(cfg.data.std)

        self.template_size = int(cfg.model.template_size)
        self.search_size = int(cfg.model.search_size)
        self.template_factor = float(cfg.data.template_factor)
        self.search_factor = float(cfg.data.search_factor)

        self.num_templates = int(getattr(cfg.data, "num_templates", 1))
        self.template_update_interval = int(getattr(cfg.test, "template_update_interval", 20))

        self._load_checkpoint(checkpoint_path)

        self.template_memory: List[torch.Tensor] = []
        self.prev_box_xywh: Optional[np.ndarray] = None
        self.h_prev_list = None

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(ckpt, dict) and "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        print(f"[Checkpoint] Loaded: {checkpoint_path}")
        print(f"[Checkpoint] Missing keys   : {len(missing)}")
        print(f"[Checkpoint] Unexpected keys: {len(unexpected)}")

    def _preprocess_crop(self, crop: Image.Image) -> torch.Tensor:
        crop = ensure_pil_rgb(crop)
        x = pil_to_tensor(crop)
        x = normalize_tensor(x, self.mean, self.std)
        return x.unsqueeze(0).to(self.device)

    def _make_template_tensor(self) -> torch.Tensor:
        if len(self.template_memory) == 0:
            raise RuntimeError("template_memory is empty")

        if len(self.template_memory) == 1:
            return self.template_memory[0].to(self.device)   # [1,3,H,W]

        stacked = torch.stack(self.template_memory, dim=1)   # [1,T,3,H,W]
        return stacked.to(self.device)

    def _extract_template(self, image: Image.Image, box_xywh: np.ndarray) -> torch.Tensor:
        crop, _ = sample_target_for_inference(
            image=image,
            bbox_xywh=box_xywh,
            area_factor=self.template_factor,
            output_size=self.template_size,
        )
        return self._preprocess_crop(crop)

    def initialize(self, first_frame: Image.Image, init_box_xywh: np.ndarray) -> None:
        first_frame = ensure_pil_rgb(first_frame)
        img_w, img_h = first_frame.size
        init_box_xywh = clip_box_xywh(init_box_xywh.astype(np.float32), img_w, img_h, min_size=2.0)

        self.prev_box_xywh = init_box_xywh.copy()
        self.h_prev_list = None

        template_t = self._extract_template(first_frame, self.prev_box_xywh)
        self.template_memory = [template_t for _ in range(max(1, self.num_templates))]

    @torch.no_grad()
    def track(self, image: Image.Image, frame_idx: int) -> Tuple[np.ndarray, float]:
        image = ensure_pil_rgb(image)

        if self.prev_box_xywh is None:
            raise RuntimeError("Tracker must be initialized first.")

        img_w, img_h = image.size
        prev_box_safe = clip_box_xywh(self.prev_box_xywh.copy(), img_w, img_h, min_size=2.0)

        search_crop, crop_info = sample_target_for_inference(
            image=image,
            bbox_xywh=prev_box_safe,
            area_factor=self.search_factor,
            output_size=self.search_size,
        )

        template_tensor = self._make_template_tensor()
        search_tensor = self._preprocess_crop(search_crop)

        outputs = self.model(
            template=template_tensor,
            search=search_tensor,
            h_prev_list=self.h_prev_list,
            return_aux=False,
        )

        pred_box_norm = outputs["pred_boxes"][0].detach().cpu().numpy().astype(np.float32)
        pred_score = float(outputs["pred_scores"][0].sigmoid().item())
        next_state = outputs["h_next_list"]

        if not np.isfinite(pred_box_norm).all():
            pred_box_xywh = prev_box_safe
            pred_score = 0.0
            self.h_prev_list = None
            self.prev_box_xywh = pred_box_xywh
            return pred_box_xywh, pred_score

        pred_box_xywh = map_box_from_crop_to_image(
            pred_box_norm_cxcywh=pred_box_norm,
            crop_info=crop_info,
            output_size=self.search_size,
            image_w=img_w,
            image_h=img_h,
        )

        if not is_finite_box_xywh(pred_box_xywh, min_size=2.0):
            pred_box_xywh = prev_box_safe
            pred_score = 0.0
            self.h_prev_list = None
            self.prev_box_xywh = pred_box_xywh
            return pred_box_xywh, pred_score

        pred_box_xywh = clip_box_xywh(pred_box_xywh, img_w, img_h, min_size=2.0)

        if not np.isfinite(pred_score):
            pred_score = 0.0

        self.h_prev_list = next_state
        self.prev_box_xywh = pred_box_xywh

        if self.template_update_interval > 0 and frame_idx % self.template_update_interval == 0:
            if is_finite_box_xywh(self.prev_box_xywh, min_size=2.0):
                new_template = self._extract_template(image, self.prev_box_xywh)
                self.template_memory.append(new_template)
                if len(self.template_memory) > self.num_templates:
                    self.template_memory = self.template_memory[-self.num_templates:]

        return pred_box_xywh, pred_score


# =========================================================
# Visualization
# =========================================================
def draw_tracking_result(
    image: Image.Image,
    gt_box_xywh: np.ndarray,
    pred_box_xywh: np.ndarray,
    text: str = "",
) -> Image.Image:
    img = ensure_pil_rgb(image.copy())
    draw = ImageDraw.Draw(img)

    gt_xyxy = xywh_to_xyxy(gt_box_xywh).tolist()
    pred_xyxy = xywh_to_xyxy(pred_box_xywh).tolist()

    draw.rectangle(gt_xyxy, outline=(0, 255, 0), width=3)
    draw.rectangle(pred_xyxy, outline=(255, 0, 0), width=3)

    if text:
        draw.text((5, 5), text, fill=(255, 255, 0))
    return img


# =========================================================
# Evaluation
# =========================================================
def evaluate_one_sequence(
    tracker: SMTrackEvaluator,
    seq: SequenceData,
    save_vis_dir: Optional[str] = None,
    save_every: int = 0,
) -> Dict[str, Any]:
    image_paths = seq.image_paths
    gt_boxes = seq.gt_boxes

    first_img = open_image_rgb(image_paths[0])
    tracker.initialize(first_img, gt_boxes[0])

    pred_boxes: List[List[float]] = [gt_boxes[0].astype(np.float32).tolist()]
    pred_scores: List[float] = [1.0]
    ious: List[float] = []

    for idx in range(1, len(image_paths)):
        img = open_image_rgb(image_paths[idx])
        gt_box = gt_boxes[idx].astype(np.float32)

        try:
            pred_box, pred_score = tracker.track(img, frame_idx=idx)
        except Exception as e:
            print(f"[Warning] sequence={seq.name} frame={idx} tracking failed: {e}")
            pred_box = clip_box_xywh(
                tracker.prev_box_xywh if tracker.prev_box_xywh is not None else gt_box,
                img.size[0],
                img.size[1],
                min_size=2.0,
            )
            pred_score = 0.0
            tracker.h_prev_list = None
            tracker.prev_box_xywh = pred_box

        iou = bbox_iou_xywh(pred_box, gt_box)

        pred_boxes.append(pred_box.tolist())
        pred_scores.append(pred_score)
        ious.append(iou)

        if save_vis_dir is not None and save_every > 0 and (idx % save_every == 0):
            ensure_dir(save_vis_dir)
            vis = draw_tracking_result(
                image=img,
                gt_box_xywh=gt_box,
                pred_box_xywh=pred_box,
                text=f"{seq.name} | f={idx} | IoU={iou:.3f} | score={pred_score:.3f}",
            )
            vis.save(os.path.join(save_vis_dir, f"{seq.name}_{idx:04d}.jpg"))

    metrics = compute_tracking_metrics(ious)
    return {
        "sequence_name": seq.name,
        "num_frames": len(image_paths),
        "metrics": metrics,
        "ious": ious,
        "pred_boxes": pred_boxes,
        "pred_scores": pred_scores,
    }


def evaluate_dataset(
    cfg,
    checkpoint_path: str,
    split: str = "val",
    max_sequences: int = -1,
    save_results: bool = True,
    save_vis: bool = False,
    save_vis_every: int = 10,
) -> Dict[str, Any]:
    if split == "train":
        split_dir = os.path.join(cfg.data.data_root, cfg.data.train_split)
    elif split == "val":
        split_dir = os.path.join(cfg.data.data_root, cfg.data.val_split)
    elif split == "test":
        split_dir = os.path.join(cfg.data.data_root, cfg.data.test_split)
    else:
        raise ValueError(f"Unsupported split: {split}")

    sequences = build_sequence_list(split_dir)
    if max_sequences > 0:
        sequences = sequences[:max_sequences]

    device = get_device()
    tracker = SMTrackEvaluator(cfg=cfg, checkpoint_path=checkpoint_path, device=device)

    print(f"[Device] {device}")
    print(f"[Split] {split}")
    print(f"[Sequences] {len(sequences)}")
    print(f"[Num Templates] {cfg.data.num_templates}")
    print(f"[Template Update Interval] {cfg.test.template_update_interval}")

    exp_dir = os.path.join(cfg.test.save_dir, f"eval_{split}")
    result_dir = os.path.join(exp_dir, "results")
    vis_dir = os.path.join(exp_dir, "visualizations")

    if save_results:
        ensure_dir(result_dir)
    if save_vis:
        ensure_dir(vis_dir)

    seq_results: List[Dict[str, Any]] = []
    all_ious: List[float] = []

    for seq_idx, seq in enumerate(sequences, start=1):
        print("-" * 100)
        print(f"[{seq_idx:04d}/{len(sequences):04d}] Evaluating {seq.name}")

        seq_vis_dir = os.path.join(vis_dir, seq.name) if save_vis else None
        out = evaluate_one_sequence(
            tracker=tracker,
            seq=seq,
            save_vis_dir=seq_vis_dir,
            save_every=save_vis_every if save_vis else 0,
        )

        metrics = out["metrics"]
        seq_results.append(out)
        all_ious.extend(out["ious"])

        print(
            f"[{seq.name}] "
            f"AO={metrics['AO']:.4f} | "
            f"SR0.5={metrics['SR0.5']:.4f} | "
            f"SR0.75={metrics['SR0.75']:.4f} | "
            f"Frames={out['num_frames']}"
        )

        if save_results:
            with open(os.path.join(result_dir, f"{seq.name}.json"), "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)

    dataset_metrics = compute_tracking_metrics(all_ious)

    summary = {
        "split": split,
        "checkpoint": checkpoint_path,
        "num_sequences": len(sequences),
        "metrics": dataset_metrics,
    }

    print("=" * 100)
    print("[Overall]")
    print(f"AO    : {dataset_metrics['AO']:.4f}")
    print(f"SR0.5 : {dataset_metrics['SR0.5']:.4f}")
    print(f"SR0.75: {dataset_metrics['SR0.75']:.4f}")
    print("=" * 100)

    if save_results:
        with open(os.path.join(exp_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


# =========================================================
# Main
# =========================================================
def main():
    cfg = get_config()

    checkpoint_path = os.path.join(
        cfg.train.output_dir,
        cfg.train.exp_name,
        "checkpoints",
        "best.pth",
    )

    split = "val"
    max_sequences = -1
    save_results = True
    save_vis = False
    save_vis_every = 10

    evaluate_dataset(
        cfg=cfg,
        checkpoint_path=checkpoint_path,
        split=split,
        max_sequences=max_sequences,
        save_results=save_results,
        save_vis=save_vis,
        save_vis_every=save_vis_every,
    )


if __name__ == "__main__":
    main()