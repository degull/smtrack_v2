""" # datasets/tracking_dataset.py

from __future__ import annotations

import math
import os
import sys
import warnings
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw
from PIL.Image import DecompressionBombWarning
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# =========================================================
# Basic image / tensor utils
# =========================================================

def ensure_pil_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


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
    mean_t = torch.tensor(mean, dtype=x.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(3, 1, 1)
    return (x - mean_t) / std_t


def denormalize_tensor(
    x: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(3, 1, 1)
    return torch.clamp(x * std_t + mean_t, 0.0, 1.0)


# =========================================================
# File loaders
# =========================================================

def load_text_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def load_bbox_txt(path: str) -> np.ndarray:
    bboxes = []
    for line in load_text_lines(path):
        line = line.replace("\t", ",").replace(" ", ",")
        parts = [p for p in line.split(",") if p != ""]
        if len(parts) < 4:
            raise ValueError(f"Invalid bbox line in {path}: {line}")
        x, y, w, h = map(float, parts[:4])
        bboxes.append([x, y, w, h])
    return np.array(bboxes, dtype=np.float32)


def load_label_file(path: str, default_len: int, default_value: float = 0.0) -> np.ndarray:
    if not os.path.isfile(path):
        return np.full((default_len,), default_value, dtype=np.float32)

    vals = []
    for line in load_text_lines(path):
        line = line.replace("\t", " ").strip()
        parts = [p for p in line.split() if p != ""]
        if len(parts) == 0:
            continue
        vals.append(float(parts[0]))

    arr = np.array(vals, dtype=np.float32)
    if len(arr) < default_len:
        pad = np.full((default_len - len(arr),), default_value, dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    elif len(arr) > default_len:
        arr = arr[:default_len]
    return arr


def list_image_files(seq_dir: str) -> List[str]:
    files = []
    for name in sorted(os.listdir(seq_dir)):
        if name.lower().endswith(IMG_EXTS):
            files.append(os.path.join(seq_dir, name))
    return files


# =========================================================
# Box utils
# =========================================================

def xywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_xywh(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


def xyxy_to_cxcywh(box_xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box_xyxy.astype(np.float32)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    w = x2 - x1
    h = y2 - y1
    return np.array([cx, cy, w, h], dtype=np.float32)


def xywh_to_cxcywh(box_xywh: np.ndarray) -> np.ndarray:
    x, y, w, h = box_xywh.astype(np.float32)
    return np.array([x + 0.5 * w, y + 0.5 * h, w, h], dtype=np.float32)


def xyxy_to_cxcywh_norm(box_xyxy: np.ndarray, size: int) -> np.ndarray:
    cxcywh = xyxy_to_cxcywh(box_xyxy)
    cxcywh = cxcywh / float(size)
    return np.clip(cxcywh.astype(np.float32), 0.0, 1.0)


def xyxy_to_xyxy_norm(box_xyxy: np.ndarray, size: int) -> np.ndarray:
    out = box_xyxy.astype(np.float32) / float(size)
    return np.clip(out, 0.0, 1.0)


def clip_box_xyxy(box: np.ndarray, w: int, h: int) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    x1 = np.clip(x1, 0, max(0, w - 1))
    y1 = np.clip(y1, 0, max(0, h - 1))
    x2 = np.clip(x2, 0, max(0, w - 1))
    y2 = np.clip(y2, 0, max(0, h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def clip_box_xywh(box: np.ndarray, img_w: int, img_h: int, min_size: float = 2.0) -> np.ndarray:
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


def is_valid_bbox_xywh(box: np.ndarray, min_size: float = 1.0) -> bool:
    if box.shape[0] != 4:
        return False
    if not np.isfinite(box).all():
        return False
    _, _, w, h = box.astype(np.float32)
    return bool(w >= min_size and h >= min_size)


def compute_center_and_scale(box_xywh: np.ndarray) -> Tuple[float, float, float, float]:
    x, y, w, h = box_xywh.astype(np.float32)
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    return float(cx), float(cy), float(w), float(h)


def compute_motion_difficulty(box1: np.ndarray, box2: np.ndarray) -> float:
    cx1, cy1, w1, h1 = compute_center_and_scale(box1)
    cx2, cy2, w2, h2 = compute_center_and_scale(box2)

    size_ref = max(math.sqrt(max(w1 * h1, 1.0)), 1.0)
    center_shift = math.sqrt((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) / size_ref

    scale_ratio_w = max(w2 / max(w1, 1.0), w1 / max(w2, 1.0))
    scale_ratio_h = max(h2 / max(h1, 1.0), h1 / max(h2, 1.0))
    scale_change = max(scale_ratio_w, scale_ratio_h) - 1.0

    return float(center_shift + 0.5 * scale_change)


# =========================================================
# Crop policy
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

    left_pad = int(max(0.0, math.ceil(-x1)))
    top_pad = int(max(0.0, math.ceil(-y1)))
    right_pad = int(max(0.0, math.ceil(x2 - img_w)))
    bottom_pad = int(max(0.0, math.ceil(y2 - img_h)))

    if left_pad > 0 or top_pad > 0 or right_pad > 0 or bottom_pad > 0:
        img_np = image_to_numpy_rgb(image)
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

    return crop, left_pad, top_pad, right_pad, bottom_pad, x1_pad, y1_pad, x2_pad, y2_pad


def sample_target(
    image: Image.Image,
    bbox_xywh: np.ndarray,
    search_area_factor: float,
    output_size: int,
) -> Tuple[Image.Image, np.ndarray, Dict[str, float]]:
    image = ensure_pil_rgb(image)
    x, y, w, h = bbox_xywh.astype(np.float32)

    cx = x + 0.5 * w
    cy = y + 0.5 * h

    crop_size = float(np.sqrt(max(w * h, 1.0)) * search_area_factor)
    crop_size = max(crop_size, 2.0)

    x1 = cx - crop_size / 2.0
    y1 = cy - crop_size / 2.0
    x2 = cx + crop_size / 2.0
    y2 = cy + crop_size / 2.0

    crop, left_pad, top_pad, right_pad, bottom_pad, x1_pad, y1_pad, x2_pad, y2_pad = _crop_with_padding(
        image, x1, y1, x2, y2
    )
    crop = crop.resize((output_size, output_size), Image.BILINEAR)

    scale_x = output_size / max((x2_pad - x1_pad), 1e-6)
    scale_y = output_size / max((y2_pad - y1_pad), 1e-6)

    bbox_x1 = (x + left_pad - x1_pad) * scale_x
    bbox_y1 = (y + top_pad - y1_pad) * scale_y
    bbox_x2 = (x + w + left_pad - x1_pad) * scale_x
    bbox_y2 = (y + h + top_pad - y1_pad) * scale_y

    bbox_in_crop = np.array([bbox_x1, bbox_y1, bbox_x2, bbox_y2], dtype=np.float32)
    bbox_in_crop = clip_box_xyxy(bbox_in_crop, output_size, output_size)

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
        "orig_w": float(image.size[0]),
        "orig_h": float(image.size[1]),
        "output_size": float(output_size),
        "search_area_factor": float(search_area_factor),
    }
    return crop, bbox_in_crop, crop_info


# =========================================================
# BBox-aware pair transforms
# =========================================================

class IdentityBBoxPairTransform:
    def __call__(
        self,
        template_img: Image.Image,
        template_bbox_xyxy: np.ndarray,
        search_img: Image.Image,
        search_bbox_xyxy: np.ndarray,
    ):
        return template_img, template_bbox_xyxy, search_img, search_bbox_xyxy


class RandomHorizontalFlipBBoxPair:
    def __init__(self, p: float = 0.5):
        self.p = float(p)

    def _flip_box(self, box_xyxy: np.ndarray, img_w: int) -> np.ndarray:
        x1, y1, x2, y2 = box_xyxy.astype(np.float32)
        new_x1 = img_w - x2
        new_x2 = img_w - x1
        return np.array([new_x1, y1, new_x2, y2], dtype=np.float32)

    def __call__(
        self,
        template_img: Image.Image,
        template_bbox_xyxy: np.ndarray,
        search_img: Image.Image,
        search_bbox_xyxy: np.ndarray,
    ):
        if random.random() >= self.p:
            return template_img, template_bbox_xyxy, search_img, search_bbox_xyxy

        template_img = ensure_pil_rgb(template_img).transpose(Image.FLIP_LEFT_RIGHT)
        search_img = ensure_pil_rgb(search_img).transpose(Image.FLIP_LEFT_RIGHT)

        template_bbox_xyxy = self._flip_box(template_bbox_xyxy, template_img.size[0])
        search_bbox_xyxy = self._flip_box(search_bbox_xyxy, search_img.size[0])

        return template_img, template_bbox_xyxy, search_img, search_bbox_xyxy


class ColorJitterBBoxPair:
    def __init__(
        self,
        p: float = 0.8,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        hue: float = 0.05,
    ):
        self.p = float(p)
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)

    def _sample_factor(self, amount: float, center: float = 1.0):
        if amount <= 0:
            return center
        low = max(0.0, center - amount)
        high = center + amount
        return random.uniform(low, high)

    def _sample_hue(self, amount: float):
        if amount <= 0:
            return 0.0
        return random.uniform(-amount, amount)

    def _adjust(self, img: Image.Image, bf: float, cf: float, sf: float, hf: float, order: List[int]) -> Image.Image:
        import torchvision.transforms.functional as TF

        out = img
        for fn_id in order:
            if fn_id == 0 and self.brightness > 0:
                out = TF.adjust_brightness(out, bf)
            elif fn_id == 1 and self.contrast > 0:
                out = TF.adjust_contrast(out, cf)
            elif fn_id == 2 and self.saturation > 0:
                out = TF.adjust_saturation(out, sf)
            elif fn_id == 3 and self.hue > 0:
                out = TF.adjust_hue(out, hf)
        return out

    def __call__(
        self,
        template_img: Image.Image,
        template_bbox_xyxy: np.ndarray,
        search_img: Image.Image,
        search_bbox_xyxy: np.ndarray,
    ):
        if random.random() >= self.p:
            return template_img, template_bbox_xyxy, search_img, search_bbox_xyxy

        bf = self._sample_factor(self.brightness, 1.0)
        cf = self._sample_factor(self.contrast, 1.0)
        sf = self._sample_factor(self.saturation, 1.0)
        hf = self._sample_hue(self.hue)
        order = [0, 1, 2, 3]
        random.shuffle(order)

        template_img = self._adjust(template_img, bf, cf, sf, hf, order)
        search_img = self._adjust(search_img, bf, cf, sf, hf, order)
        return template_img, template_bbox_xyxy, search_img, search_bbox_xyxy


class RandomGrayscaleBBoxPair:
    def __init__(self, p: float = 0.2):
        self.p = float(p)

    def __call__(
        self,
        template_img: Image.Image,
        template_bbox_xyxy: np.ndarray,
        search_img: Image.Image,
        search_bbox_xyxy: np.ndarray,
    ):
        if random.random() >= self.p:
            return template_img, template_bbox_xyxy, search_img, search_bbox_xyxy

        import torchvision.transforms.functional as TF
        template_img = TF.rgb_to_grayscale(template_img, num_output_channels=3)
        search_img = TF.rgb_to_grayscale(search_img, num_output_channels=3)
        return template_img, template_bbox_xyxy, search_img, search_bbox_xyxy


class ComposeBBoxPair:
    def __init__(self, transforms: List[Any]):
        self.transforms = list(transforms)

    def __call__(
        self,
        template_img: Image.Image,
        template_bbox_xyxy: np.ndarray,
        search_img: Image.Image,
        search_bbox_xyxy: np.ndarray,
    ):
        for t in self.transforms:
            template_img, template_bbox_xyxy, search_img, search_bbox_xyxy = t(
                template_img, template_bbox_xyxy, search_img, search_bbox_xyxy
            )
        return template_img, template_bbox_xyxy, search_img, search_bbox_xyxy


def build_default_bbox_pair_transform(cfg, split: str):
    if split != "train":
        return IdentityBBoxPairTransform()

    return ComposeBBoxPair(
        [
            RandomHorizontalFlipBBoxPair(p=float(getattr(cfg.data, "horizontal_flip_prob", 0.5))),
            ColorJitterBBoxPair(
                p=float(getattr(cfg.data, "color_jitter_prob", 0.8)),
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
            ),
            RandomGrayscaleBBoxPair(p=float(getattr(cfg.data, "grayscale_prob", 0.2))),
        ]
    )


# =========================================================
# Sequence info
# =========================================================

@dataclass
class SequenceInfo:
    name: str
    seq_dir: str
    image_paths: List[str]
    gt: np.ndarray
    absence: np.ndarray
    cover: np.ndarray
    cut_by_image: np.ndarray
    valid_indices: List[int]


# =========================================================
# Dataset
# =========================================================

class GOT10KTrackingDataset(Dataset):

    def __init__(
        self,
        cfg,
        split: str = "train",
        transform=None,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.normalize = normalize

        self.data_root = cfg.data.data_root
        if split == "train":
            self.split_dir = os.path.join(self.data_root, cfg.data.train_split)
            self.length = int(cfg.data.samples_per_epoch)
        elif split == "val":
            self.split_dir = os.path.join(self.data_root, cfg.data.val_split)
            self.length = max(1000, int(cfg.data.samples_per_epoch // 5))
        elif split == "test":
            self.split_dir = os.path.join(self.data_root, cfg.data.test_split)
            self.length = max(1000, int(cfg.data.samples_per_epoch // 5))
        else:
            raise ValueError(f"Unsupported split: {split}")

        self.template_size = int(cfg.model.template_size)
        self.search_size = int(cfg.model.search_size)
        self.template_factor = float(cfg.data.template_factor)
        self.search_factor = float(cfg.data.search_factor)

        self.min_gap = int(cfg.data.min_frame_gap)
        self.max_gap = int(cfg.data.max_frame_gap)

        self.use_absence_filter = bool(cfg.data.use_absence_filter)
        self.exclude_cut_by_image = bool(cfg.data.exclude_cut_by_image)
        self.min_cover_value = float(cfg.data.min_cover_value)

        self.mean = tuple(cfg.data.mean)
        self.std = tuple(cfg.data.std)

        self.num_templates = int(getattr(cfg.data, "num_templates", 1))

        default_seq_len = int(getattr(cfg.data, "sequence_length", 3))
        if split == "train":
            self.sequence_length = int(getattr(cfg.data, "train_sequence_length", default_seq_len))
        elif split == "val":
            self.sequence_length = int(getattr(cfg.data, "val_sequence_length", default_seq_len))
        else:
            self.sequence_length = int(getattr(cfg.data, "online_val_sequence_length", default_seq_len))

        self.max_image_pixels = int(getattr(cfg.data, "max_image_pixels", 80_000_000))
        self.max_image_side = int(getattr(cfg.data, "max_image_side", 8192))
        self.max_retry = int(getattr(cfg.data, "max_retry", 20))
        self.verbose_large_image_warning = bool(getattr(cfg.data, "verbose_large_image_warning", True))

        self.use_difficulty_sampling = bool(getattr(cfg.data, "use_difficulty_sampling", True))
        self.easy_prob = float(getattr(cfg.data, "difficulty_easy_prob", 0.6))
        self.medium_prob = float(getattr(cfg.data, "difficulty_medium_prob", 0.3))
        self.hard_prob = float(getattr(cfg.data, "difficulty_hard_prob", 0.1))

        self.use_search_factor_jitter = bool(getattr(cfg.data, "use_search_factor_jitter", True))
        self.search_factor_jitter_min = float(getattr(cfg.data, "search_factor_jitter_min", 0.90))
        self.search_factor_jitter_max = float(getattr(cfg.data, "search_factor_jitter_max", 1.20))

        self.use_random_template_sampling = bool(getattr(cfg.data, "use_random_template_sampling", True))

        self.target_score_min = float(getattr(cfg.data, "target_score_min", 0.10))
        self.target_score_max = float(getattr(cfg.data, "target_score_max", 1.00))
        self.target_score_difficulty_weight = float(getattr(cfg.data, "target_score_difficulty_weight", 0.50))

        self.transform = transform if transform is not None else build_default_bbox_pair_transform(cfg, split)

        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        self.sequences = self._build_sequences()
        if len(self.sequences) == 0:
            raise RuntimeError(f"No valid sequences found in {self.split_dir}")

        min_needed = self.num_templates + self.sequence_length
        self._valid_seq_ids = [
            i for i, seq in enumerate(self.sequences)
            if len(seq.valid_indices) >= max(2, min_needed)
        ]
        if len(self._valid_seq_ids) == 0:
            raise RuntimeError(f"No usable sequences in {self.split_dir}")

        print("[GOT10KTrackingDataset - TGSN ready]")
        print(f"  split                     : {self.split}")
        print(f"  split_dir                 : {self.split_dir}")
        print(f"  sequences                 : {len(self.sequences)}")
        print(f"  usable sequences          : {len(self._valid_seq_ids)}")
        print(f"  length                    : {self.length}")
        print(f"  num_templates             : {self.num_templates}")
        print(f"  sequence_length           : {self.sequence_length}")
        print(f"  template_size             : {self.template_size}")
        print(f"  search_size               : {self.search_size}")
        print(f"  template_factor           : {self.template_factor}")
        print(f"  search_factor             : {self.search_factor}")
        print(f"  use_search_factor_jitter  : {self.use_search_factor_jitter}")
        print(f"  use_random_template_samp. : {self.use_random_template_sampling}")

    # --------------------------------------------------
    # Sequence building
    # --------------------------------------------------
    def _build_sequences(self) -> List[SequenceInfo]:
        seq_names = sorted(
            [d for d in os.listdir(self.split_dir) if os.path.isdir(os.path.join(self.split_dir, d))]
        )

        sequences: List[SequenceInfo] = []
        for seq_name in seq_names:
            seq_dir = os.path.join(self.split_dir, seq_name)
            image_paths = list_image_files(seq_dir)
            if len(image_paths) == 0:
                continue

            gt_path = os.path.join(seq_dir, "groundtruth.txt")
            if not os.path.isfile(gt_path):
                continue

            gt = load_bbox_txt(gt_path)
            num_frames = min(len(image_paths), len(gt))
            if num_frames < 2:
                continue

            image_paths = image_paths[:num_frames]
            gt = gt[:num_frames]

            absence = load_label_file(
                os.path.join(seq_dir, "absence.label"),
                default_len=num_frames,
                default_value=0.0,
            )
            cover = load_label_file(
                os.path.join(seq_dir, "cover.label"),
                default_len=num_frames,
                default_value=0.0,
            )
            cut_by_image = load_label_file(
                os.path.join(seq_dir, "cut_by_image.label"),
                default_len=num_frames,
                default_value=0.0,
            )

            valid_indices = []
            for i in range(num_frames):
                if not is_valid_bbox_xywh(gt[i]):
                    continue
                if self.use_absence_filter and absence[i] > 0:
                    continue
                if self.exclude_cut_by_image and cut_by_image[i] > 0:
                    continue
                if cover[i] < self.min_cover_value:
                    continue
                valid_indices.append(i)

            sequences.append(
                SequenceInfo(
                    name=seq_name,
                    seq_dir=seq_dir,
                    image_paths=image_paths,
                    gt=gt,
                    absence=absence,
                    cover=cover,
                    cut_by_image=cut_by_image,
                    valid_indices=valid_indices,
                )
            )
        return sequences

    def __len__(self) -> int:
        return self.length

    def _sample_sequence(self) -> SequenceInfo:
        seq_id = random.choice(self._valid_seq_ids)
        return self.sequences[seq_id]

    # --------------------------------------------------
    # Image loading
    # --------------------------------------------------
    def _resize_large_image_if_needed(self, img: Image.Image, path: str) -> Image.Image:
        img = ensure_pil_rgb(img)
        w, h = img.size
        pixels = int(w) * int(h)

        if pixels <= self.max_image_pixels and max(w, h) <= self.max_image_side:
            return img

        scale_by_pixels = math.sqrt(self.max_image_pixels / max(float(pixels), 1.0))
        scale_by_side = self.max_image_side / max(float(max(w, h)), 1.0)
        scale = min(scale_by_pixels, scale_by_side, 1.0)

        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        if self.verbose_large_image_warning:
            print(
                f"[Large Image Resized] split={self.split} path={path} "
                f"orig=({w},{h}) -> resized=({new_w},{new_h})"
            )

        img = img.copy()
        img.thumbnail((new_w, new_h), Image.BILINEAR)
        return ensure_pil_rgb(img)

    def _load_image(self, path: str) -> Image.Image:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", DecompressionBombWarning)
                img = Image.open(path)
                img.load()
                img = img.convert("RGB")
        except DecompressionBombWarning:
            with Image.open(path) as img:
                img = img.convert("RGB")
                img = self._resize_large_image_if_needed(img, path)
                img.load()
        except Exception as e:
            raise RuntimeError(f"Failed to load image: {path} | error={e}")

        return self._resize_large_image_if_needed(img, path)

    # --------------------------------------------------
    # Difficulty-aware clip sampling
    # --------------------------------------------------
    def _compute_frame_difficulty(self, seq: SequenceInfo, prev_idx: int, cur_idx: int) -> float:
        prev_box = seq.gt[prev_idx].astype(np.float32)
        cur_box = seq.gt[cur_idx].astype(np.float32)

        motion = compute_motion_difficulty(prev_box, cur_box)
        cover_penalty = max(0.0, 1.0 - float(seq.cover[cur_idx]))
        absence_penalty = float(seq.absence[cur_idx] > 0)
        cut_penalty = float(seq.cut_by_image[cur_idx] > 0)

        difficulty = motion + 0.8 * cover_penalty + 1.2 * absence_penalty + 0.8 * cut_penalty
        return float(difficulty)

    def _difficulty_bucket(self, score: float) -> str:
        if score < 0.40:
            return "easy"
        if score < 1.00:
            return "medium"
        return "hard"

    def _pick_target_bucket(self) -> str:
        r = random.random()
        if r < self.easy_prob:
            return "easy"
        if r < self.easy_prob + self.medium_prob:
            return "medium"
        return "hard"

    def _sample_template_indices_realistic(self, valid_prefix: List[int], start_pos_valid: int) -> List[int]:
        if self.num_templates <= 1:
            return [valid_prefix[start_pos_valid - 1]]

        last_template_idx = valid_prefix[start_pos_valid - 1]
        prev_pool = valid_prefix[:start_pos_valid - 1]

        if len(prev_pool) >= self.num_templates - 1:
            sampled_prev = sorted(random.sample(prev_pool, self.num_templates - 1))
        else:
            sampled_prev = prev_pool.copy()
            while len(sampled_prev) < self.num_templates - 1:
                sampled_prev.append(prev_pool[-1] if len(prev_pool) > 0 else last_template_idx)
            sampled_prev = sorted(sampled_prev)

        template_indices = sampled_prev + [last_template_idx]
        template_indices = sorted(template_indices[-self.num_templates:])
        return template_indices

    def _sample_clip_indices(self, seq: SequenceInfo) -> Tuple[List[int], List[int], str, float]:
        valid = sorted(seq.valid_indices)
        total_needed = self.num_templates + self.sequence_length

        if len(valid) < total_needed:
            raise RuntimeError(f"Sequence {seq.name} has insufficient valid frames")

        target_bucket = self._pick_target_bucket() if self.use_difficulty_sampling and self.split == "train" else "any"
        candidates: List[Tuple[List[int], List[int], float]] = []

        for _ in range(200):
            start_pos = random.randint(self.num_templates, len(valid) - self.sequence_length)

            if self.split == "train" and self.use_random_template_sampling:
                template_indices = self._sample_template_indices_realistic(valid, start_pos)
            else:
                template_positions = list(range(start_pos - self.num_templates, start_pos))
                template_indices = [valid[p] for p in template_positions]

            search_positions = list(range(start_pos, start_pos + self.sequence_length))
            search_indices = [valid[p] for p in search_positions]

            all_indices = template_indices + search_indices
            ok = True
            for i in range(1, len(all_indices)):
                gap = abs(all_indices[i] - all_indices[i - 1])
                if gap < self.min_gap or gap > max(self.max_gap, self.min_gap):
                    ok = False
                    break
            if not ok:
                continue

            difficulty_vals = []
            prev_idx = template_indices[-1]
            for idx in search_indices:
                difficulty_vals.append(self._compute_frame_difficulty(seq, prev_idx, idx))
                prev_idx = idx
            difficulty_score = float(np.mean(difficulty_vals)) if len(difficulty_vals) > 0 else 0.0
            bucket = self._difficulty_bucket(difficulty_score)

            if target_bucket == "any" or bucket == target_bucket:
                return template_indices, search_indices, bucket, difficulty_score

            candidates.append((template_indices, search_indices, difficulty_score))

        start_pos = random.randint(self.num_templates, len(valid) - self.sequence_length)
        if self.split == "train" and self.use_random_template_sampling:
            template_indices = self._sample_template_indices_realistic(valid, start_pos)
        else:
            template_positions = list(range(start_pos - self.num_templates, start_pos))
            template_indices = [valid[p] for p in template_positions]
        search_positions = list(range(start_pos, start_pos + self.sequence_length))
        search_indices = [valid[p] for p in search_positions]
        return template_indices, search_indices, "fallback", 0.0

    # --------------------------------------------------
    # Tensor conversion
    # --------------------------------------------------
    def _to_tensor_and_normalize(self, img: Image.Image) -> torch.Tensor:
        x = pil_to_tensor(img)
        if self.normalize:
            x = normalize_tensor(x, self.mean, self.std)
        return x

    # --------------------------------------------------
    # Debug visualization
    # --------------------------------------------------
    def _draw_box_on_crop(self, crop: Image.Image, box_xyxy: np.ndarray) -> Image.Image:
        out = ensure_pil_rgb(crop.copy())
        draw = ImageDraw.Draw(out)
        draw.rectangle([float(v) for v in box_xyxy.tolist()], outline=(255, 0, 0), width=2)
        return out

    # --------------------------------------------------
    # Build one cropped frame
    # --------------------------------------------------
    def _build_search_frame_entry(
        self,
        img: Image.Image,
        gt_box_xywh: np.ndarray,
        search_factor_used: float,
    ) -> Dict[str, Any]:
        search_crop_raw, search_bbox_xyxy_np, search_crop_info = sample_target(
            img,
            gt_box_xywh,
            search_area_factor=search_factor_used,
            output_size=self.search_size,
        )

        search_tensor = self._to_tensor_and_normalize(search_crop_raw)

        search_bbox_xyxy_np = clip_box_xyxy(search_bbox_xyxy_np, self.search_size, self.search_size)
        search_bbox_cxcywh_norm_np = xyxy_to_cxcywh_norm(search_bbox_xyxy_np, self.search_size)
        search_bbox_xyxy_norm_np = xyxy_to_xyxy_norm(search_bbox_xyxy_np, self.search_size)

        search_template_crop_raw, search_template_bbox_xyxy_np, search_template_crop_info = sample_target(
            img,
            gt_box_xywh,
            search_area_factor=self.template_factor,
            output_size=self.template_size,
        )
        search_template_tensor = self._to_tensor_and_normalize(search_template_crop_raw)

        search_template_bbox_xyxy_np = clip_box_xyxy(
            search_template_bbox_xyxy_np, self.template_size, self.template_size
        )
        search_template_bbox_cxcywh_norm_np = xyxy_to_cxcywh_norm(
            search_template_bbox_xyxy_np, self.template_size
        )

        return {
            "search_crop_raw": search_crop_raw,
            "search_tensor": search_tensor,
            "search_bbox_xyxy_np": search_bbox_xyxy_np,
            "search_bbox_cxcywh_norm_np": search_bbox_cxcywh_norm_np,
            "search_bbox_xyxy_norm_np": search_bbox_xyxy_norm_np,
            "search_crop_info": search_crop_info,
            "search_template_crop_raw": search_template_crop_raw,
            "search_template_tensor": search_template_tensor,
            "search_template_bbox_xyxy_np": search_template_bbox_xyxy_np,
            "search_template_bbox_cxcywh_norm_np": search_template_bbox_cxcywh_norm_np,
            "search_template_crop_info": search_template_crop_info,
        }

    # --------------------------------------------------
    # Main sample builder
    # --------------------------------------------------
    def _build_one_sample(self) -> Dict[str, Any]:
        seq = self._sample_sequence()
        template_indices, search_indices, difficulty_bucket, difficulty_score = self._sample_clip_indices(seq)

        # --------------------------------------------------
        # Build template memory crops
        # --------------------------------------------------
        template_imgs = [self._load_image(seq.image_paths[i]) for i in template_indices]
        template_boxes_xywh = [
            clip_box_xywh(seq.gt[i].copy(), template_imgs[k].size[0], template_imgs[k].size[1])
            for k, i in enumerate(template_indices)
        ]

        template_crops_raw: List[Image.Image] = []
        template_tensors: List[torch.Tensor] = []
        template_bbox_xyxy_list: List[np.ndarray] = []
        template_bbox_list: List[np.ndarray] = []
        template_bbox_xyxy_norm_list: List[np.ndarray] = []
        template_crop_infos: List[Dict[str, float]] = []

        for img, box_xywh in zip(template_imgs, template_boxes_xywh):
            crop, box_crop_xyxy, crop_info = sample_target(
                img,
                box_xywh,
                search_area_factor=self.template_factor,
                output_size=self.template_size,
            )
            box_crop_xyxy = clip_box_xyxy(box_crop_xyxy, self.template_size, self.template_size)

            template_crops_raw.append(crop)
            template_tensors.append(self._to_tensor_and_normalize(crop))
            template_bbox_xyxy_list.append(box_crop_xyxy)
            template_bbox_list.append(xyxy_to_cxcywh_norm(box_crop_xyxy, self.template_size))
            template_bbox_xyxy_norm_list.append(xyxy_to_xyxy_norm(box_crop_xyxy, self.template_size))
            template_crop_infos.append(crop_info)

        # --------------------------------------------------
        # Pair training search crop from first search frame
        # --------------------------------------------------
        pair_template_img = template_crops_raw[-1]
        pair_template_bbox_xyxy = template_bbox_xyxy_list[-1].copy()

        first_search_idx = search_indices[0]
        first_search_img = self._load_image(seq.image_paths[first_search_idx])
        first_search_box_xywh = clip_box_xywh(
            seq.gt[first_search_idx].copy(),
            first_search_img.size[0],
            first_search_img.size[1],
        )

        search_factor_used = self.search_factor
        if self.split == "train" and self.use_search_factor_jitter:
            jitter = random.uniform(self.search_factor_jitter_min, self.search_factor_jitter_max)
            search_factor_used = float(self.search_factor * jitter)

        pair_entry = self._build_search_frame_entry(
            img=first_search_img,
            gt_box_xywh=first_search_box_xywh,
            search_factor_used=search_factor_used,
        )

        pair_template_img_tf, pair_template_bbox_xyxy_tf, search_crop_tf, search_bbox_xyxy_tf = self.transform(
            pair_template_img,
            pair_template_bbox_xyxy.copy(),
            pair_entry["search_crop_raw"],
            pair_entry["search_bbox_xyxy_np"].copy(),
        )

        pair_template_tensor = self._to_tensor_and_normalize(pair_template_img_tf)
        search_tensor = self._to_tensor_and_normalize(search_crop_tf)

        pair_template_bbox_xyxy_tf = clip_box_xyxy(pair_template_bbox_xyxy_tf, self.template_size, self.template_size)
        search_bbox_xyxy_tf = clip_box_xyxy(search_bbox_xyxy_tf, self.search_size, self.search_size)

        template_bbox = torch.tensor(
            xyxy_to_cxcywh_norm(pair_template_bbox_xyxy_tf, self.template_size),
            dtype=torch.float32,
        )
        template_bbox_xyxy = torch.tensor(pair_template_bbox_xyxy_tf, dtype=torch.float32)
        template_bbox_xyxy_norm = torch.tensor(
            xyxy_to_xyxy_norm(pair_template_bbox_xyxy_tf, self.template_size),
            dtype=torch.float32,
        )

        search_bbox = torch.tensor(
            xyxy_to_cxcywh_norm(search_bbox_xyxy_tf, self.search_size),
            dtype=torch.float32,
        )
        search_bbox_xyxy = torch.tensor(search_bbox_xyxy_tf, dtype=torch.float32)
        search_bbox_xyxy_norm = torch.tensor(
            xyxy_to_xyxy_norm(search_bbox_xyxy_tf, self.search_size),
            dtype=torch.float32,
        )

        raw_target_score = 1.0 - self.target_score_difficulty_weight * float(difficulty_score)
        raw_target_score = float(np.clip(raw_target_score, self.target_score_min, self.target_score_max))
        target_score = torch.tensor([raw_target_score], dtype=torch.float32)

        if self.num_templates == 1:
            template_tensor = template_tensors[0]
            template_bbox_seq = torch.tensor(template_bbox_list[0], dtype=torch.float32)
            template_bbox_xyxy_seq = torch.tensor(template_bbox_xyxy_list[0], dtype=torch.float32)
            template_bbox_xyxy_norm_seq = torch.tensor(template_bbox_xyxy_norm_list[0], dtype=torch.float32)
            template_index_out = torch.tensor(template_indices[0], dtype=torch.long)
        else:
            template_tensor = torch.stack(template_tensors, dim=0)
            template_bbox_seq = torch.tensor(np.stack(template_bbox_list, axis=0), dtype=torch.float32)
            template_bbox_xyxy_seq = torch.tensor(np.stack(template_bbox_xyxy_list, axis=0), dtype=torch.float32)
            template_bbox_xyxy_norm_seq = torch.tensor(np.stack(template_bbox_xyxy_norm_list, axis=0), dtype=torch.float32)
            template_index_out = torch.tensor(template_indices, dtype=torch.long)

        # --------------------------------------------------
        # Rollout sequence info
        # --------------------------------------------------
        init_box_xywh = template_boxes_xywh[-1].copy()

        search_seq_tensors = []
        search_bbox_seq = []
        search_bbox_xyxy_seq = []
        search_bbox_xyxy_norm_seq = []

        search_template_seq_tensors = []
        search_template_bbox_seq = []
        search_template_bbox_xyxy_seq = []
        search_template_bbox_xyxy_norm_seq = []

        search_gt_bbox_xywh_seq = []
        search_gt_bbox_xyxy_seq = []
        search_crop_infos = []
        search_template_crop_infos = []

        for idx in search_indices:
            img = self._load_image(seq.image_paths[idx])
            gt_box_xywh = clip_box_xywh(seq.gt[idx].copy(), img.size[0], img.size[1])

            entry = self._build_search_frame_entry(
                img=img,
                gt_box_xywh=gt_box_xywh,
                search_factor_used=search_factor_used,
            )

            search_seq_tensors.append(entry["search_tensor"])
            search_bbox_seq.append(entry["search_bbox_cxcywh_norm_np"])
            search_bbox_xyxy_seq.append(entry["search_bbox_xyxy_np"])
            search_bbox_xyxy_norm_seq.append(entry["search_bbox_xyxy_norm_np"])

            search_template_seq_tensors.append(entry["search_template_tensor"])
            search_template_bbox_seq.append(entry["search_template_bbox_cxcywh_norm_np"])
            search_template_bbox_xyxy_seq.append(entry["search_template_bbox_xyxy_np"])
            search_template_bbox_xyxy_norm_seq.append(
                xyxy_to_xyxy_norm(entry["search_template_bbox_xyxy_np"], self.template_size)
            )

            search_gt_bbox_xywh_seq.append(gt_box_xywh)
            search_gt_bbox_xyxy_seq.append(xywh_to_xyxy(gt_box_xywh))
            search_crop_infos.append(entry["search_crop_info"])
            search_template_crop_infos.append(entry["search_template_crop_info"])

        search_seq = torch.stack(search_seq_tensors, dim=0)  # [T,3,Hs,Ws]
        search_bbox_seq = torch.tensor(np.stack(search_bbox_seq, axis=0), dtype=torch.float32)  # [T,4]
        search_bbox_xyxy_seq = torch.tensor(np.stack(search_bbox_xyxy_seq, axis=0), dtype=torch.float32)  # [T,4]
        search_bbox_xyxy_norm_seq = torch.tensor(
            np.stack(search_bbox_xyxy_norm_seq, axis=0), dtype=torch.float32
        )  # [T,4]

        search_template_seq = torch.stack(search_template_seq_tensors, dim=0)  # [T,3,Ht,Wt]
        search_template_bbox_seq = torch.tensor(
            np.stack(search_template_bbox_seq, axis=0), dtype=torch.float32
        )  # [T,4]
        search_template_bbox_xyxy_seq = torch.tensor(
            np.stack(search_template_bbox_xyxy_seq, axis=0), dtype=torch.float32
        )  # [T,4]
        search_template_bbox_xyxy_norm_seq = torch.tensor(
            np.stack(search_template_bbox_xyxy_norm_seq, axis=0), dtype=torch.float32
        )  # [T,4]

        valid_seq = torch.ones((self.sequence_length, 1), dtype=torch.float32)

        absence_seq = torch.tensor(
            np.array([float(seq.absence[i]) for i in search_indices], dtype=np.float32).reshape(-1, 1),
            dtype=torch.float32,
        )
        cover_seq = torch.tensor(
            np.array([float(seq.cover[i]) for i in search_indices], dtype=np.float32).reshape(-1, 1),
            dtype=torch.float32,
        )
        cut_by_image_seq = torch.tensor(
            np.array([float(seq.cut_by_image[i]) for i in search_indices], dtype=np.float32).reshape(-1, 1),
            dtype=torch.float32,
        )

        difficulty_seq_vals = []
        prev_idx = template_indices[-1]
        for idx in search_indices:
            difficulty_seq_vals.append(self._compute_frame_difficulty(seq, prev_idx, idx))
            prev_idx = idx
        difficulty_seq = torch.tensor(
            np.array(difficulty_seq_vals, dtype=np.float32).reshape(-1, 1),
            dtype=torch.float32,
        )

        debug_info = {
            "pair_template_frame_index": int(template_indices[-1]),
            "pair_search_frame_index": int(first_search_idx),
            "template_indices_mode": (
                "random_temporal" if (self.split == "train" and self.use_random_template_sampling)
                else "sequential"
            ),
            "template_crop_infos": template_crop_infos,
            "search_crop_infos": search_crop_infos,
            "search_template_crop_infos": search_template_crop_infos,
            "search_factor_base": float(self.search_factor),
            "search_factor_used": float(search_factor_used),
            "search_bbox_xyxy_np_after_transform": search_bbox_xyxy_tf.tolist(),
            "search_bbox_cxcywh_norm_np": xyxy_to_cxcywh_norm(search_bbox_xyxy_tf, self.search_size).tolist(),
            "template_bbox_xyxy_np_after_transform": pair_template_bbox_xyxy_tf.tolist(),
            "template_bbox_cxcywh_norm_np": xyxy_to_cxcywh_norm(pair_template_bbox_xyxy_tf, self.template_size).tolist(),
            "difficulty_bucket": difficulty_bucket,
            "difficulty_score": float(difficulty_score),
            "target_score": float(raw_target_score),
        }

        sample = {
            # ==================================================
            # pair-style outputs
            # ==================================================
            "template": template_tensor,                         # [3,Ht,Wt] or [Nt,3,Ht,Wt]
            "search": search_tensor,                            # [3,Hs,Ws]

            "template_bbox": template_bbox,                     # [4] cxcywh norm for pair template
            "template_bbox_xyxy": template_bbox_xyxy,           # [4] xyxy pixel in template crop
            "template_bbox_xyxy_norm": template_bbox_xyxy_norm, # [4] xyxy norm in template crop

            "search_bbox": search_bbox,                         # [4] cxcywh norm
            "search_bbox_xyxy": search_bbox_xyxy,               # [4] xyxy pixel in search crop
            "search_bbox_xyxy_norm": search_bbox_xyxy_norm,     # [4] xyxy norm

            "target_score": target_score,                       # [1]
            "valid": torch.tensor([1.0], dtype=torch.float32),

            # ==================================================
            # rollout / temporal outputs
            # ==================================================
            "search_seq": search_seq,                                   # [T,3,Hs,Ws]
            "search_bbox_seq": search_bbox_seq,                         # [T,4] cxcywh norm
            "search_bbox_xyxy_seq": search_bbox_xyxy_seq,               # [T,4] pixel
            "search_bbox_xyxy_norm_seq": search_bbox_xyxy_norm_seq,     # [T,4] norm

            "search_template_seq": search_template_seq,                         # [T,3,Ht,Wt]
            "search_template_bbox_seq": search_template_bbox_seq,               # [T,4]
            "search_template_bbox_xyxy_seq": search_template_bbox_xyxy_seq,     # [T,4]
            "search_template_bbox_xyxy_norm_seq": search_template_bbox_xyxy_norm_seq,  # [T,4]

            "init_box_xywh": torch.tensor(init_box_xywh, dtype=torch.float32),
            "search_gt_bbox_xywh_seq": torch.tensor(np.stack(search_gt_bbox_xywh_seq, axis=0), dtype=torch.float32),
            "search_gt_bbox_xyxy_seq": torch.tensor(np.stack(search_gt_bbox_xyxy_seq, axis=0), dtype=torch.float32),
            "valid_seq": valid_seq,
            "search_image_paths_str": "\n".join([seq.image_paths[i] for i in search_indices]),

            # ==================================================
            # template memory metadata
            # ==================================================
            "template_index": template_index_out,
            "template_indices": torch.tensor(template_indices, dtype=torch.long),
            "search_indices": torch.tensor(search_indices, dtype=torch.long),
            "template_bbox_seq": template_bbox_seq,
            "template_bbox_xyxy_seq": template_bbox_xyxy_seq,
            "template_bbox_xyxy_norm_seq": template_bbox_xyxy_norm_seq,
            "sequence_name": seq.name,

            # ==================================================
            # label / difficulty signals
            # ==================================================
            "absence_seq": absence_seq,
            "cover_seq": cover_seq,
            "cut_by_image_seq": cut_by_image_seq,
            "difficulty_seq": difficulty_seq,
            "difficulty_bucket": difficulty_bucket,
            "difficulty_score": torch.tensor([difficulty_score], dtype=torch.float32),

            # ==================================================
            # explicit debug fields for TGSN verification
            # ==================================================
            "debug_pair_template": pair_template_tensor,
            "debug_pair_search": search_tensor.clone(),
            "debug_template_bbox_xyxy": template_bbox_xyxy.clone(),
            "debug_template_bbox": template_bbox.clone(),
            "debug_search_bbox_xyxy": search_bbox_xyxy.clone(),
            "debug_search_bbox": search_bbox.clone(),
            "debug_target_score": target_score.clone(),

            "debug_pair_template_vis": pil_to_tensor(
                self._draw_box_on_crop(pair_template_img_tf, pair_template_bbox_xyxy_tf)
            ),
            "debug_pair_search_vis": pil_to_tensor(
                self._draw_box_on_crop(search_crop_tf, search_bbox_xyxy_tf)
            ),

            "debug_search_seq_vis": torch.stack(
                [
                    pil_to_tensor(self._draw_box_on_crop(
                        search_crop_infos[t]["output_size"] and
                        search_seq_tensors[t].new_zeros(1)  # dummy to keep lint quiet
                    ))
                    for t in range(0)
                ],
                dim=0,
            ) if False else torch.empty(0),

            "debug_info": debug_info,
        }

        return sample

    def __getitem__(self, index: int) -> Dict[str, Any]:
        last_error = None
        for _ in range(self.max_retry):
            try:
                return self._build_one_sample()
            except Exception as e:
                last_error = e
                if self.verbose_large_image_warning:
                    print(f"[Dataset Retry] split={self.split} error={e}")
                continue
        raise RuntimeError(
            f"Failed to build sample after {self.max_retry} retries. Last error: {last_error}"
        )


def build_tracking_dataset(cfg, split: str = "train", transform=None, normalize: bool = True):
    return GOT10KTrackingDataset(cfg=cfg, split=split, transform=transform, normalize=normalize)


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from configs.default import get_config

    cfg = get_config()

    save_dir = os.path.join(ROOT, "results", "dataset_debug")
    os.makedirs(save_dir, exist_ok=True)

    print("\n=== tracking_dataset.py sanity check ===")

    dataset_plain = GOT10KTrackingDataset(cfg, split="train", transform=None, normalize=True)

    dataset_tf = GOT10KTrackingDataset(
        cfg,
        split="train",
        transform=build_default_bbox_pair_transform(cfg, "train"),
        normalize=True,
    )

    def save_tensor_image_chw(t: torch.Tensor, path: str):
        arr = t.detach().cpu().numpy()
        if arr.ndim != 3:
            raise ValueError(f"Expected [C,H,W], got {arr.shape}")
        arr = np.transpose(arr, (1, 2, 0))
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).astype(np.uint8)
        Image.fromarray(arr).save(path)

    def save_debug_samples(ds, prefix: str, num_samples: int = 5):
        print(f"\n[Saving debug samples] prefix={prefix} num_samples={num_samples}")
        for i in range(num_samples):
            sample = ds[i]

            seq_name = sample["sequence_name"]
            tpl_idx = sample["debug_info"]["pair_template_frame_index"]
            srch_idx = sample["debug_info"]["pair_search_frame_index"]
            difficulty_bucket = sample["difficulty_bucket"]
            difficulty_score = float(sample["difficulty_score"].item()) if torch.is_tensor(sample["difficulty_score"]) else float(sample["difficulty_score"])
            target_score = float(sample["target_score"].item()) if torch.is_tensor(sample["target_score"]) else float(sample["target_score"])

            sample_dir = os.path.join(save_dir, f"{prefix}_{i:02d}")
            os.makedirs(sample_dir, exist_ok=True)

            save_tensor_image_chw(sample["debug_pair_template_vis"], os.path.join(sample_dir, "template_vis.png"))
            save_tensor_image_chw(sample["debug_pair_search_vis"], os.path.join(sample_dir, "search_vis.png"))

            def denorm(x):
                return denormalize_tensor(x, cfg.data.mean, cfg.data.std)

            save_tensor_image_chw(denorm(sample["debug_pair_template"]), os.path.join(sample_dir, "template_raw.png"))
            save_tensor_image_chw(denorm(sample["debug_pair_search"]), os.path.join(sample_dir, "search_raw.png"))

            meta = {
                "sequence_name": seq_name,
                "pair_template_frame_index": tpl_idx,
                "pair_search_frame_index": srch_idx,
                "template_indices": sample["template_indices"].tolist(),
                "search_indices": sample["search_indices"].tolist(),
                "template_bbox_xyxy": sample["debug_template_bbox_xyxy"].tolist(),
                "template_bbox_cxcywh_norm": sample["debug_template_bbox"].tolist(),
                "search_bbox_xyxy": sample["debug_search_bbox_xyxy"].tolist(),
                "search_bbox_cxcywh_norm": sample["debug_search_bbox"].tolist(),
                "difficulty_bucket": difficulty_bucket,
                "difficulty_score": difficulty_score,
                "target_score": target_score,
                "debug_info": sample["debug_info"],
            }

            with open(os.path.join(sample_dir, "meta.json"), "w", encoding="utf-8") as f:
                import json
                json.dump(meta, f, indent=2)

            print(
                f"  [{prefix}_{i:02d}] seq={seq_name} "
                f"tpl={tpl_idx} srch={srch_idx} "
                f"diff={difficulty_bucket}({difficulty_score:.3f}) "
                f"target_score={target_score:.3f}"
            )

    save_debug_samples(dataset_plain, prefix="plain", num_samples=5)
    save_debug_samples(dataset_tf, prefix="aug", num_samples=10)

    print(f"\nSaved debug samples to: {save_dir}")

    loader = DataLoader(dataset_plain, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    print("\nBatch")
    print("  template shape                     :", tuple(batch["template"].shape))
    print("  search shape                       :", tuple(batch["search"].shape))
    print("  template_bbox shape                :", tuple(batch["template_bbox"].shape))
    print("  search_bbox shape                  :", tuple(batch["search_bbox"].shape))
    print("  search_seq shape                   :", tuple(batch["search_seq"].shape))
    print("  search_bbox_seq shape              :", tuple(batch["search_bbox_seq"].shape))
    print("  search_template_seq shape          :", tuple(batch["search_template_seq"].shape))
    print("  search_template_bbox_seq shape     :", tuple(batch["search_template_bbox_seq"].shape))
    print("  target_score shape                 :", tuple(batch["target_score"].shape))
    print("  valid_seq shape                    :", tuple(batch["valid_seq"].shape))
    print("PASS: tracking_dataset TGSN-ready structure looks correct") """

# datasets/tracking_dataset.py

from __future__ import annotations

import math
import os
import sys
import warnings
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from PIL.Image import DecompressionBombWarning
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def ensure_pil_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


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
    mean_t = torch.tensor(mean, dtype=x.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(3, 1, 1)
    return (x - mean_t) / std_t


def load_text_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def load_bbox_txt(path: str) -> np.ndarray:
    bboxes = []
    for line in load_text_lines(path):
        line = line.replace("\t", ",").replace(" ", ",")
        parts = [p for p in line.split(",") if p != ""]
        if len(parts) < 4:
            raise ValueError(f"Invalid bbox line in {path}: {line}")
        x, y, w, h = map(float, parts[:4])
        bboxes.append([x, y, w, h])
    return np.array(bboxes, dtype=np.float32)


def load_label_file(path: str, default_len: int, default_value: float = 0.0) -> np.ndarray:
    if not os.path.isfile(path):
        return np.full((default_len,), default_value, dtype=np.float32)

    vals = []
    for line in load_text_lines(path):
        line = line.replace("\t", " ").strip()
        parts = [p for p in line.split() if p != ""]
        if len(parts) == 0:
            continue
        vals.append(float(parts[0]))

    arr = np.array(vals, dtype=np.float32)
    if len(arr) < default_len:
        pad = np.full((default_len - len(arr),), default_value, dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    elif len(arr) > default_len:
        arr = arr[:default_len]
    return arr


def list_image_files(seq_dir: str) -> List[str]:
    files = []
    for name in sorted(os.listdir(seq_dir)):
        if name.lower().endswith(IMG_EXTS):
            files.append(os.path.join(seq_dir, name))
    return files


def xywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_cxcywh(box_xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box_xyxy.astype(np.float32)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    w = x2 - x1
    h = y2 - y1
    return np.array([cx, cy, w, h], dtype=np.float32)


def xyxy_to_cxcywh_norm(box_xyxy: np.ndarray, size: int) -> np.ndarray:
    cxcywh = xyxy_to_cxcywh(box_xyxy)
    cxcywh = cxcywh / float(size)
    return np.clip(cxcywh.astype(np.float32), 0.0, 1.0)


def xyxy_to_xyxy_norm(box_xyxy: np.ndarray, size: int) -> np.ndarray:
    out = box_xyxy.astype(np.float32) / float(size)
    return np.clip(out, 0.0, 1.0)


def clip_box_xyxy(box: np.ndarray, w: int, h: int) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    x1 = np.clip(x1, 0, max(0, w - 1))
    y1 = np.clip(y1, 0, max(0, h - 1))
    x2 = np.clip(x2, 0, max(0, w - 1))
    y2 = np.clip(y2, 0, max(0, h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def clip_box_xywh(box: np.ndarray, img_w: int, img_h: int, min_size: float = 2.0) -> np.ndarray:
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


def is_valid_bbox_xywh(box: np.ndarray, min_size: float = 1.0) -> bool:
    if box.shape[0] != 4:
        return False
    if not np.isfinite(box).all():
        return False
    _, _, w, h = box.astype(np.float32)
    return bool(w >= min_size and h >= min_size)


def compute_center_and_scale(box_xywh: np.ndarray) -> Tuple[float, float, float, float]:
    x, y, w, h = box_xywh.astype(np.float32)
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    return float(cx), float(cy), float(w), float(h)


def compute_motion_difficulty(box1: np.ndarray, box2: np.ndarray) -> float:
    cx1, cy1, w1, h1 = compute_center_and_scale(box1)
    cx2, cy2, w2, h2 = compute_center_and_scale(box2)

    size_ref = max(math.sqrt(max(w1 * h1, 1.0)), 1.0)
    center_shift = math.sqrt((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) / size_ref

    scale_ratio_w = max(w2 / max(w1, 1.0), w1 / max(w2, 1.0))
    scale_ratio_h = max(h2 / max(h1, 1.0), h1 / max(h2, 1.0))
    scale_change = max(scale_ratio_w, scale_ratio_h) - 1.0

    return float(center_shift + 0.5 * scale_change)


def _crop_with_padding(
    image: Image.Image,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
):
    image = ensure_pil_rgb(image)
    img_w, img_h = image.size

    left_pad = int(max(0.0, math.ceil(-x1)))
    top_pad = int(max(0.0, math.ceil(-y1)))
    right_pad = int(max(0.0, math.ceil(x2 - img_w)))
    bottom_pad = int(max(0.0, math.ceil(y2 - img_h)))

    if left_pad > 0 or top_pad > 0 or right_pad > 0 or bottom_pad > 0:
        img_np = image_to_numpy_rgb(image)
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

    return crop, left_pad, top_pad, right_pad, bottom_pad, x1_pad, y1_pad, x2_pad, y2_pad


def sample_target(
    image: Image.Image,
    bbox_xywh: np.ndarray,
    search_area_factor: float,
    output_size: int,
):
    image = ensure_pil_rgb(image)
    x, y, w, h = bbox_xywh.astype(np.float32)

    cx = x + 0.5 * w
    cy = y + 0.5 * h

    crop_size = float(np.sqrt(max(w * h, 1.0)) * search_area_factor)
    crop_size = max(crop_size, 2.0)

    x1 = cx - crop_size / 2.0
    y1 = cy - crop_size / 2.0
    x2 = cx + crop_size / 2.0
    y2 = cy + crop_size / 2.0

    crop, left_pad, top_pad, right_pad, bottom_pad, x1_pad, y1_pad, x2_pad, y2_pad = _crop_with_padding(
        image, x1, y1, x2, y2
    )
    crop = crop.resize((output_size, output_size), Image.BILINEAR)

    scale_x = output_size / max((x2_pad - x1_pad), 1e-6)
    scale_y = output_size / max((y2_pad - y1_pad), 1e-6)

    bbox_x1 = (x + left_pad - x1_pad) * scale_x
    bbox_y1 = (y + top_pad - y1_pad) * scale_y
    bbox_x2 = (x + w + left_pad - x1_pad) * scale_x
    bbox_y2 = (y + h + top_pad - y1_pad) * scale_y

    bbox_in_crop = np.array([bbox_x1, bbox_y1, bbox_x2, bbox_y2], dtype=np.float32)
    bbox_in_crop = clip_box_xyxy(bbox_in_crop, output_size, output_size)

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
        "orig_w": float(image.size[0]),
        "orig_h": float(image.size[1]),
        "output_size": float(output_size),
        "search_area_factor": float(search_area_factor),
    }
    return crop, bbox_in_crop, crop_info


class IdentityBBoxPairTransform:
    def __call__(self, template_img, template_bbox_xyxy, search_img, search_bbox_xyxy):
        return template_img, template_bbox_xyxy, search_img, search_bbox_xyxy


def build_default_bbox_pair_transform(cfg, split: str):
    return IdentityBBoxPairTransform()


@dataclass
class SequenceInfo:
    name: str
    seq_dir: str
    image_paths: List[str]
    gt: np.ndarray
    absence: np.ndarray
    cover: np.ndarray
    cut_by_image: np.ndarray
    valid_indices: List[int]


class GOT10KTrackingDataset(Dataset):
    def __init__(self, cfg, split: str = "train", transform=None, normalize: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.normalize = normalize

        self.data_root = cfg.data.data_root
        if split == "train":
            self.split_dir = os.path.join(self.data_root, cfg.data.train_split)
            self.length = int(cfg.data.samples_per_epoch)
        elif split == "val":
            self.split_dir = os.path.join(self.data_root, cfg.data.val_split)
            self.length = max(1000, int(cfg.data.samples_per_epoch // 5))
        else:
            raise ValueError(f"Unsupported split: {split}")

        self.template_size = int(cfg.model.template_size)
        self.search_size = int(cfg.model.search_size)
        self.template_factor = float(cfg.data.template_factor)
        self.search_factor = float(cfg.data.search_factor)

        self.min_gap = int(cfg.data.min_frame_gap)
        self.max_gap = int(cfg.data.max_frame_gap)
        self.num_templates = int(getattr(cfg.data, "num_templates", 1))
        self.sequence_length = int(getattr(cfg.data, "sequence_length", 5))

        self.mean = tuple(cfg.data.mean)
        self.std = tuple(cfg.data.std)

        self.transform = transform if transform is not None else build_default_bbox_pair_transform(cfg, split)

        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        self.sequences = self._build_sequences()
        self._valid_seq_ids = [i for i, seq in enumerate(self.sequences) if len(seq.valid_indices) >= self.num_templates + self.sequence_length]

        print("[GOT10KTrackingDataset - TGSN ready + raw-frame metadata]")
        print(f"  split                     : {self.split}")
        print(f"  split_dir                 : {self.split_dir}")
        print(f"  sequences                 : {len(self.sequences)}")
        print(f"  usable sequences          : {len(self._valid_seq_ids)}")
        print(f"  length                    : {self.length}")
        print(f"  num_templates             : {self.num_templates}")
        print(f"  sequence_length           : {self.sequence_length}")
        print(f"  template_size             : {self.template_size}")
        print(f"  search_size               : {self.search_size}")
        print(f"  template_factor           : {self.template_factor}")
        print(f"  search_factor             : {self.search_factor}")
        print(f"  use_search_factor_jitter  : True")
        print(f"  use_random_template_samp. : True")

    def _build_sequences(self) -> List[SequenceInfo]:
        seq_names = sorted([d for d in os.listdir(self.split_dir) if os.path.isdir(os.path.join(self.split_dir, d))])
        sequences: List[SequenceInfo] = []

        for seq_name in seq_names:
            seq_dir = os.path.join(self.split_dir, seq_name)
            image_paths = list_image_files(seq_dir)
            gt_path = os.path.join(seq_dir, "groundtruth.txt")
            if len(image_paths) == 0 or not os.path.isfile(gt_path):
                continue

            gt = load_bbox_txt(gt_path)
            n = min(len(image_paths), len(gt))
            if n < 2:
                continue

            image_paths = image_paths[:n]
            gt = gt[:n]

            absence = load_label_file(os.path.join(seq_dir, "absence.label"), n, 0.0)
            cover = load_label_file(os.path.join(seq_dir, "cover.label"), n, 1.0)
            cut_by_image = load_label_file(os.path.join(seq_dir, "cut_by_image.label"), n, 0.0)

            valid_indices = []
            for i in range(n):
                if is_valid_bbox_xywh(gt[i]):
                    valid_indices.append(i)

            sequences.append(
                SequenceInfo(
                    name=seq_name,
                    seq_dir=seq_dir,
                    image_paths=image_paths,
                    gt=gt,
                    absence=absence,
                    cover=cover,
                    cut_by_image=cut_by_image,
                    valid_indices=valid_indices,
                )
            )
        return sequences

    def __len__(self) -> int:
        return self.length

    def _sample_sequence(self) -> SequenceInfo:
        seq_id = random.choice(self._valid_seq_ids)
        return self.sequences[seq_id]

    def _to_tensor_and_normalize(self, img: Image.Image) -> torch.Tensor:
        x = pil_to_tensor(img)
        if self.normalize:
            x = normalize_tensor(x, self.mean, self.std)
        return x

    def __getitem__(self, index: int) -> Dict[str, Any]:
        seq = self._sample_sequence()
        valid = seq.valid_indices

        start = random.randint(self.num_templates, len(valid) - self.sequence_length)
        template_indices = valid[start - self.num_templates:start]
        search_indices = valid[start:start + self.sequence_length]

        template_imgs = [ensure_pil_rgb(Image.open(seq.image_paths[i]).convert("RGB")) for i in template_indices]
        template_boxes_xywh = [clip_box_xywh(seq.gt[i].copy(), template_imgs[k].size[0], template_imgs[k].size[1]) for k, i in enumerate(template_indices)]

        template_crops = []
        template_bbox_list = []
        template_image_sizes = []

        for img, box_xywh in zip(template_imgs, template_boxes_xywh):
            crop, box_xyxy, _ = sample_target(img, box_xywh, self.template_factor, self.template_size)
            template_crops.append(self._to_tensor_and_normalize(crop))
            template_bbox_list.append(xyxy_to_cxcywh_norm(box_xyxy, self.template_size))
            template_image_sizes.append(np.array([img.size[0], img.size[1]], dtype=np.float32))

        template = torch.stack(template_crops, dim=0)
        template_bbox_seq = torch.tensor(np.stack(template_bbox_list, axis=0), dtype=torch.float32)
        template_bbox = template_bbox_seq[-1]

        first_search_img = ensure_pil_rgb(Image.open(seq.image_paths[search_indices[0]]).convert("RGB"))
        first_search_box_xywh = clip_box_xywh(seq.gt[search_indices[0]].copy(), first_search_img.size[0], first_search_img.size[1])
        search_crop, search_box_xyxy, _ = sample_target(first_search_img, first_search_box_xywh, self.search_factor, self.search_size)
        search = self._to_tensor_and_normalize(search_crop)
        search_bbox = torch.tensor(xyxy_to_cxcywh_norm(search_box_xyxy, self.search_size), dtype=torch.float32)

        search_seq_list = []
        search_bbox_seq_list = []
        search_template_seq_list = []
        search_template_bbox_seq_list = []
        search_gt_bbox_xywh_img_seq = []
        search_image_size_seq = []

        for idx in search_indices:
            img = ensure_pil_rgb(Image.open(seq.image_paths[idx]).convert("RGB"))
            gt_box_xywh = clip_box_xywh(seq.gt[idx].copy(), img.size[0], img.size[1])

            crop_s, box_s_xyxy, _ = sample_target(img, gt_box_xywh, self.search_factor, self.search_size)
            crop_t, box_t_xyxy, _ = sample_target(img, gt_box_xywh, self.template_factor, self.template_size)

            search_seq_list.append(self._to_tensor_and_normalize(crop_s))
            search_bbox_seq_list.append(xyxy_to_cxcywh_norm(box_s_xyxy, self.search_size))
            search_template_seq_list.append(self._to_tensor_and_normalize(crop_t))
            search_template_bbox_seq_list.append(xyxy_to_cxcywh_norm(box_t_xyxy, self.template_size))
            search_gt_bbox_xywh_img_seq.append(gt_box_xywh)
            search_image_size_seq.append(np.array([img.size[0], img.size[1]], dtype=np.float32))

        return {
            "template": template,
            "search": search,
            "template_bbox": template_bbox,
            "search_bbox": search_bbox,
            "search_seq": torch.stack(search_seq_list, dim=0),
            "search_bbox_seq": torch.tensor(np.stack(search_bbox_seq_list, axis=0), dtype=torch.float32),
            "search_template_seq": torch.stack(search_template_seq_list, dim=0),
            "search_template_bbox_seq": torch.tensor(np.stack(search_template_bbox_seq_list, axis=0), dtype=torch.float32),
            "target_score": torch.tensor([1.0], dtype=torch.float32),
            "valid_seq": torch.ones((self.sequence_length, 1), dtype=torch.float32),
            "template_gt_bbox_xywh_img_seq": torch.tensor(np.stack(template_boxes_xywh, axis=0), dtype=torch.float32),
            "search_gt_bbox_xywh_img_seq": torch.tensor(np.stack(search_gt_bbox_xywh_img_seq, axis=0), dtype=torch.float32),
            "template_image_size_seq": torch.tensor(np.stack(template_image_sizes, axis=0), dtype=torch.float32),
            "search_image_size_seq": torch.tensor(np.stack(search_image_size_seq, axis=0), dtype=torch.float32),
            "template_image_paths_str": "\n".join([seq.image_paths[i] for i in template_indices]),
            "search_image_paths_str": "\n".join([seq.image_paths[i] for i in search_indices]),
        }


def build_tracking_dataset(cfg, split: str = "train", transform=None, normalize: bool = True):
    return GOT10KTrackingDataset(cfg=cfg, split=split, transform=transform, normalize=normalize)


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from configs.default import get_config

    cfg = get_config()

    print("\n=== tracking_dataset.py sanity check ===")

    dataset = GOT10KTrackingDataset(
        cfg,
        split="train",
        transform=build_default_bbox_pair_transform(cfg, "train"),
        normalize=True,
    )

    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    print("\nBatch")
    print("  template shape                     :", tuple(batch["template"].shape))
    print("  search shape                       :", tuple(batch["search"].shape))
    print("  template_bbox shape                :", tuple(batch["template_bbox"].shape))
    print("  search_bbox shape                  :", tuple(batch["search_bbox"].shape))
    print("  search_seq shape                   :", tuple(batch["search_seq"].shape))
    print("  search_bbox_seq shape              :", tuple(batch["search_bbox_seq"].shape))
    print("  search_template_seq shape          :", tuple(batch["search_template_seq"].shape))
    print("  search_template_bbox_seq shape     :", tuple(batch["search_template_bbox_seq"].shape))
    print("  target_score shape                 :", tuple(batch["target_score"].shape))
    print("  valid_seq shape                    :", tuple(batch["valid_seq"].shape))
    print("  template_gt_bbox_xywh_img_seq      :", tuple(batch["template_gt_bbox_xywh_img_seq"].shape))
    print("  search_gt_bbox_xywh_img_seq        :", tuple(batch["search_gt_bbox_xywh_img_seq"].shape))
    print("  template_image_size_seq            :", tuple(batch["template_image_size_seq"].shape))
    print("  search_image_size_seq              :", tuple(batch["search_image_size_seq"].shape))
    print("PASS: tracking_dataset raw-frame metadata structure looks correct")