# datasets/tracking_dataset.py

from __future__ import annotations

import math
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from PIL.Image import DecompressionBombWarning
from torch.utils.data import Dataset


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# =========================================================
# RGB-safe image utils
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

    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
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
    bboxes = []
    lines = load_text_lines(path)
    for line in lines:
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
    lines = load_text_lines(path)
    for line in lines:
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
        lower = name.lower()
        if lower.endswith(IMG_EXTS):
            files.append(os.path.join(seq_dir, name))
    return files


def clip_box_xyxy(box: np.ndarray, w: int, h: int) -> np.ndarray:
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


def is_valid_bbox_xywh(box: np.ndarray, min_size: float = 1.0) -> bool:
    if box.shape[0] != 4:
        return False
    x, y, w, h = box.astype(np.float32)
    if not np.isfinite(box).all():
        return False
    if w < min_size or h < min_size:
        return False
    return True


def clip_box_xywh(box: np.ndarray, img_w: int, img_h: int, min_size: float = 2.0) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)

    w = max(float(w), min_size)
    h = max(float(h), min_size)

    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h

    x1 = np.clip(x1, 0.0, max(0.0, img_w - 1.0))
    y1 = np.clip(y1, 0.0, max(0.0, img_h - 1.0))
    x2 = np.clip(x2, x1 + min_size, max(x1 + min_size, float(img_w)))
    y2 = np.clip(y2, y1 + min_size, max(y1 + min_size, float(img_h)))

    w_new = max(x2 - x1, min_size)
    h_new = max(y2 - y1, min_size)

    if x1 + w_new > img_w:
        x1 = max(0.0, img_w - w_new)
    if y1 + h_new > img_h:
        y1 = max(0.0, img_h - h_new)

    return np.array([x1, y1, w_new, h_new], dtype=np.float32)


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
    crop = ensure_pil_rgb(crop)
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
        "crop_mode": "gt_center",
        "crop_x1": float(x1),
        "crop_y1": float(y1),
        "crop_x2": float(x2),
        "crop_y2": float(y2),
        "crop_size": float(crop_size),
        "left_pad": float(left_pad),
        "top_pad": float(top_pad),
        "right_pad": float(right_pad),
        "bottom_pad": float(bottom_pad),
    }
    return crop, bbox_in_crop, crop_info


def jitter_bbox_for_search(
    bbox_xywh: np.ndarray,
    img_w: int,
    img_h: int,
    center_jitter_factor: float = 0.25,
    scale_jitter_factor: float = 0.12,
    aspect_jitter_factor: float = 0.10,
    box_perturb_factor: float = 0.10,
    min_box_size: float = 2.0,
) -> np.ndarray:
    x, y, w, h = bbox_xywh.astype(np.float32)

    w = max(float(w), min_box_size)
    h = max(float(h), min_box_size)

    cx = x + 0.5 * w
    cy = y + 0.5 * h

    cx += np.random.randn() * center_jitter_factor * w
    cy += np.random.randn() * center_jitter_factor * h

    scale_noise = float(np.exp(np.random.randn() * scale_jitter_factor))
    w *= scale_noise
    h *= scale_noise

    aspect_noise = float(np.exp(np.random.randn() * aspect_jitter_factor))
    w *= math.sqrt(aspect_noise)
    h /= math.sqrt(aspect_noise)

    cx += np.random.randn() * box_perturb_factor * w
    cy += np.random.randn() * box_perturb_factor * h
    w *= max(0.2, 1.0 + np.random.randn() * box_perturb_factor)
    h *= max(0.2, 1.0 + np.random.randn() * box_perturb_factor)

    w = max(float(w), min_box_size)
    h = max(float(h), min_box_size)

    x_new = cx - 0.5 * w
    y_new = cy - 0.5 * h

    out = np.array([x_new, y_new, w, h], dtype=np.float32)
    out = clip_box_xywh(out, img_w=img_w, img_h=img_h, min_size=min_box_size)
    return out


def sample_target_with_reference(
    image: Image.Image,
    gt_bbox_xywh: np.ndarray,
    reference_bbox_xywh: np.ndarray,
    search_area_factor: float,
    output_size: int,
) -> Tuple[Image.Image, np.ndarray, Dict[str, float]]:
    image = ensure_pil_rgb(image)
    x_ref, y_ref, w_ref, h_ref = reference_bbox_xywh.astype(np.float32)
    x_gt, y_gt, w_gt, h_gt = gt_bbox_xywh.astype(np.float32)

    cx_ref = x_ref + 0.5 * w_ref
    cy_ref = y_ref + 0.5 * h_ref

    crop_size = float(np.sqrt(max(w_ref * h_ref, 1.0)) * search_area_factor)
    crop_size = max(crop_size, 2.0)

    x1 = cx_ref - crop_size / 2.0
    y1 = cy_ref - crop_size / 2.0
    x2 = cx_ref + crop_size / 2.0
    y2 = cy_ref + crop_size / 2.0

    crop, left_pad, top_pad, right_pad, bottom_pad, x1_pad, y1_pad, x2_pad, y2_pad = _crop_with_padding(
        image, x1, y1, x2, y2
    )
    crop = ensure_pil_rgb(crop)
    crop = crop.resize((output_size, output_size), Image.BILINEAR)

    scale_x = output_size / max((x2_pad - x1_pad), 1e-6)
    scale_y = output_size / max((y2_pad - y1_pad), 1e-6)

    bbox_x1 = (x_gt + left_pad - x1_pad) * scale_x
    bbox_y1 = (y_gt + top_pad - y1_pad) * scale_y
    bbox_x2 = (x_gt + w_gt + left_pad - x1_pad) * scale_x
    bbox_y2 = (y_gt + h_gt + top_pad - y1_pad) * scale_y

    bbox_in_crop = np.array([bbox_x1, bbox_y1, bbox_x2, bbox_y2], dtype=np.float32)
    bbox_in_crop = clip_box_xyxy(bbox_in_crop, output_size, output_size)

    crop_info = {
        "crop_mode": "reference_center",
        "crop_x1": float(x1),
        "crop_y1": float(y1),
        "crop_x2": float(x2),
        "crop_y2": float(y2),
        "crop_size": float(crop_size),
        "left_pad": float(left_pad),
        "top_pad": float(top_pad),
        "right_pad": float(right_pad),
        "bottom_pad": float(bottom_pad),
        "reference_x": float(x_ref),
        "reference_y": float(y_ref),
        "reference_w": float(w_ref),
        "reference_h": float(h_ref),
        "gt_x": float(x_gt),
        "gt_y": float(y_gt),
        "gt_w": float(w_gt),
        "gt_h": float(h_gt),
    }
    return crop, bbox_in_crop, crop_info


def xyxy_to_cxcywh_norm(box_xyxy: np.ndarray, size: int) -> np.ndarray:
    x1, y1, x2, y2 = box_xyxy.astype(np.float32)
    cx = (x1 + x2) * 0.5 / size
    cy = (y1 + y2) * 0.5 / size
    w = (x2 - x1) / size
    h = (y2 - y1) / size
    out = np.array([cx, cy, w, h], dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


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
    """
    Sequence-aware GOT-10K dataset.

    Main outputs:
        template:
            [3,Ht,Wt] if num_templates == 1
            [Tt,3,Ht,Wt] if num_templates > 1

        search_seq:
            [Ts,3,Hs,Ws]

        search_bbox_seq:
            [Ts,4] normalized cxcywh

        search_template_seq:
            [Ts,3,Ht,Wt]
            template-sized crops from each search frame GT target,
            used for template-update training.

        valid_seq:
            [Ts,1]

    Compatibility outputs:
        search:
            last search tensor [3,Hs,Ws]
        search_bbox:
            last search bbox [4]
    """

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
        self.transform = transform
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
        self.return_sequence = bool(getattr(cfg.data, "return_sequence", True))

        # split-aware sequence length
        default_seq_len = int(getattr(cfg.data, "sequence_length", 3))
        if split == "train":
            self.sequence_length = int(getattr(cfg.data, "train_sequence_length", default_seq_len))
        elif split == "val":
            self.sequence_length = int(getattr(cfg.data, "val_sequence_length", default_seq_len))
        else:
            self.sequence_length = int(getattr(cfg.data, "online_val_sequence_length", default_seq_len))

        self.enable_search_noise = bool(getattr(cfg.data, "enable_search_noise", True))
        self.search_noise_prob = float(getattr(cfg.data, "search_noise_prob", 1.0))
        self.center_jitter_factor = float(getattr(cfg.data, "center_jitter_factor", 0.25))
        self.scale_jitter_factor = float(getattr(cfg.data, "scale_jitter_factor", 0.12))
        self.aspect_jitter_factor = float(getattr(cfg.data, "aspect_jitter_factor", 0.10))
        self.box_perturb_factor = float(getattr(cfg.data, "box_perturb_factor", 0.10))
        self.min_box_size = float(getattr(cfg.data, "min_box_size", 2.0))

        # large image guard
        self.max_image_pixels = int(getattr(cfg.data, "max_image_pixels", 80_000_000))
        self.max_image_side = int(getattr(cfg.data, "max_image_side", 8192))
        self.max_retry = int(getattr(cfg.data, "max_retry", 20))
        self.verbose_large_image_warning = bool(getattr(cfg.data, "verbose_large_image_warning", True))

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
            raise RuntimeError(
                f"No sequences with >={min_needed} valid frames found in {self.split_dir}"
            )

        print(f"[GOT10KTrackingDataset]")
        print(f"  split                 : {self.split}")
        print(f"  split_dir             : {self.split_dir}")
        print(f"  sequences             : {len(self.sequences)}")
        print(f"  usable sequences      : {len(self._valid_seq_ids)}")
        print(f"  dataset length        : {self.length}")
        print(f"  transform             : {self.transform}")
        print(f"  normalize             : {self.normalize}")
        print(f"  return_sequence       : {self.return_sequence}")
        print(f"  num_templates         : {self.num_templates}")
        print(f"  sequence_length       : {self.sequence_length}")
        print(f"  enable_search_noise   : {self.enable_search_noise}")
        print(f"  search_noise_prob     : {self.search_noise_prob}")
        print(f"  center_jitter_factor  : {self.center_jitter_factor}")
        print(f"  scale_jitter_factor   : {self.scale_jitter_factor}")
        print(f"  aspect_jitter_factor  : {self.aspect_jitter_factor}")
        print(f"  box_perturb_factor    : {self.box_perturb_factor}")
        print(f"  min_box_size          : {self.min_box_size}")
        print(f"  max_image_pixels      : {self.max_image_pixels}")
        print(f"  max_image_side        : {self.max_image_side}")
        print(f"  max_retry             : {self.max_retry}")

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
                f"orig=({w},{h}) pixels={pixels} -> resized=({new_w},{new_h})"
            )

        img = img.copy()
        img.thumbnail((new_w, new_h), Image.BILINEAR)
        img = ensure_pil_rgb(img)
        return img

    def _load_image(self, path: str) -> Image.Image:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", DecompressionBombWarning)
                img = Image.open(path)
                img.load()
                img = img.convert("RGB")
        except DecompressionBombWarning:
            if self.verbose_large_image_warning:
                print(f"[DecompressionBombWarning Caught] split={self.split} path={path}")

            with Image.open(path) as img:
                img = img.convert("RGB")
                img = self._resize_large_image_if_needed(img, path)
                img.load()
        except Exception as e:
            raise RuntimeError(f"Failed to load image: {path} | error={e}")

        img = self._resize_large_image_if_needed(img, path)
        return ensure_pil_rgb(img)

    def _should_apply_search_noise(self) -> bool:
        if self.split != "train":
            return False
        if not self.enable_search_noise:
            return False
        return random.random() < self.search_noise_prob

    def _make_search_reference_box(
        self,
        gt_box_xywh: np.ndarray,
        search_img: Image.Image,
    ) -> Tuple[np.ndarray, float]:
        img_w, img_h = search_img.size

        if self._should_apply_search_noise():
            ref_box = jitter_bbox_for_search(
                gt_box_xywh,
                img_w=img_w,
                img_h=img_h,
                center_jitter_factor=self.center_jitter_factor,
                scale_jitter_factor=self.scale_jitter_factor,
                aspect_jitter_factor=self.aspect_jitter_factor,
                box_perturb_factor=self.box_perturb_factor,
                min_box_size=self.min_box_size,
            )
            return ref_box, 1.0

        ref_box = clip_box_xywh(
            gt_box_xywh.copy(),
            img_w=img_w,
            img_h=img_h,
            min_size=self.min_box_size,
        )
        return ref_box, 0.0

    def _sample_clip_indices(self, seq: SequenceInfo) -> Tuple[List[int], List[int]]:
        valid = sorted(seq.valid_indices)
        total_needed = self.num_templates + self.sequence_length

        if len(valid) < total_needed:
            raise RuntimeError(
                f"Sequence {seq.name} has insufficient valid frames: "
                f"{len(valid)} < {total_needed}"
            )

        for _ in range(100):
            start_pos = random.randint(self.num_templates, len(valid) - self.sequence_length)

            template_positions = list(range(start_pos - self.num_templates, start_pos))
            search_positions = list(range(start_pos, start_pos + self.sequence_length))

            template_indices = [valid[p] for p in template_positions]
            search_indices = [valid[p] for p in search_positions]

            all_indices = template_indices + search_indices

            ok = True
            for i in range(1, len(all_indices)):
                gap = abs(all_indices[i] - all_indices[i - 1])
                if gap < self.min_gap:
                    ok = False
                    break
                if gap > max(self.max_gap, self.min_gap):
                    ok = False
                    break

            if ok:
                return template_indices, search_indices

        start_pos = random.randint(self.num_templates, len(valid) - self.sequence_length)
        template_positions = list(range(start_pos - self.num_templates, start_pos))
        search_positions = list(range(start_pos, start_pos + self.sequence_length))

        template_indices = [valid[p] for p in template_positions]
        search_indices = [valid[p] for p in search_positions]
        return template_indices, search_indices

    def _apply_transforms_single_pair(
        self,
        template_img: Image.Image,
        search_img: Image.Image,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        template_img = ensure_pil_rgb(template_img)
        search_img = ensure_pil_rgb(search_img)

        if self.transform is not None:
            template_t, search_t = self.transform(template_img, search_img)
        else:
            template_t = pil_to_tensor(template_img)
            search_t = pil_to_tensor(search_img)

        if not isinstance(template_t, torch.Tensor) or template_t.dim() != 3:
            raise TypeError(
                f"transform must return template tensor [C,H,W], got {type(template_t)} "
                f"with shape {getattr(template_t, 'shape', None)}"
            )
        if not isinstance(search_t, torch.Tensor) or search_t.dim() != 3:
            raise TypeError(
                f"transform must return search tensor [C,H,W], got {type(search_t)} "
                f"with shape {getattr(search_t, 'shape', None)}"
            )

        if self.normalize and self.transform is None:
            template_t = normalize_tensor(template_t, self.mean, self.std)
            search_t = normalize_tensor(search_t, self.mean, self.std)

        return template_t, search_t

    def _apply_sequence_transforms(
        self,
        template_crops: List[Image.Image],
        search_crops: List[Image.Image],
        search_template_crops: List[Image.Image],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        template_crops = [ensure_pil_rgb(x) for x in template_crops]
        search_crops = [ensure_pil_rgb(x) for x in search_crops]
        search_template_crops = [ensure_pil_rgb(x) for x in search_template_crops]

        if self.transform is None:
            template_tensors = [pil_to_tensor(x) for x in template_crops]
            search_tensors = [pil_to_tensor(x) for x in search_crops]
            search_template_tensors = [pil_to_tensor(x) for x in search_template_crops]

            if self.normalize:
                template_tensors = [normalize_tensor(x, self.mean, self.std) for x in template_tensors]
                search_tensors = [normalize_tensor(x, self.mean, self.std) for x in search_tensors]
                search_template_tensors = [
                    normalize_tensor(x, self.mean, self.std) for x in search_template_tensors
                ]
        else:
            ref_search = search_crops[0]
            ref_template = template_crops[0]

            template_tensors = []
            for template_img in template_crops:
                t_t, _ = self._apply_transforms_single_pair(template_img, ref_search)
                template_tensors.append(t_t)

            search_tensors = []
            for search_img in search_crops:
                _, s_t = self._apply_transforms_single_pair(ref_template, search_img)
                search_tensors.append(s_t)

            search_template_tensors = []
            for upd_template_img in search_template_crops:
                t_t, _ = self._apply_transforms_single_pair(upd_template_img, ref_search)
                search_template_tensors.append(t_t)

        if self.num_templates == 1:
            template_tensor = template_tensors[0]
        else:
            template_tensor = torch.stack(template_tensors, dim=0)

        search_seq_tensor = torch.stack(search_tensors, dim=0)
        search_template_seq_tensor = torch.stack(search_template_tensors, dim=0)
        return template_tensor, search_seq_tensor, search_template_seq_tensor

    def _build_one_sample(self) -> Dict[str, Any]:
        seq = self._sample_sequence()
        template_indices, search_indices = self._sample_clip_indices(seq)

        template_imgs = [self._load_image(seq.image_paths[i]) for i in template_indices]
        search_imgs = [self._load_image(seq.image_paths[i]) for i in search_indices]

        template_boxes_xywh = [seq.gt[i].copy() for i in template_indices]
        search_boxes_xywh = [seq.gt[i].copy() for i in search_indices]

        template_crops: List[Image.Image] = []
        template_boxes_crop_xyxy: List[np.ndarray] = []
        template_crop_infos: List[Dict[str, float]] = []

        for img, box_xywh in zip(template_imgs, template_boxes_xywh):
            crop, box_crop_xyxy, crop_info = sample_target(
                img,
                box_xywh,
                search_area_factor=self.template_factor,
                output_size=self.template_size,
            )
            template_crops.append(ensure_pil_rgb(crop))
            template_boxes_crop_xyxy.append(box_crop_xyxy)
            template_crop_infos.append(crop_info)

        search_crops: List[Image.Image] = []
        search_boxes_crop_xyxy: List[np.ndarray] = []
        search_crop_infos: List[Dict[str, float]] = []
        search_reference_boxes_xywh: List[np.ndarray] = []
        search_noise_flags: List[float] = []

        search_template_crops: List[Image.Image] = []

        for img, gt_box_xywh in zip(search_imgs, search_boxes_xywh):
            ref_box_xywh, noise_flag = self._make_search_reference_box(gt_box_xywh, img)
            crop, box_crop_xyxy, crop_info = sample_target_with_reference(
                img,
                gt_bbox_xywh=gt_box_xywh,
                reference_bbox_xywh=ref_box_xywh,
                search_area_factor=self.search_factor,
                output_size=self.search_size,
            )

            upd_crop, _, _ = sample_target(
                img,
                gt_box_xywh,
                search_area_factor=self.template_factor,
                output_size=self.template_size,
            )

            search_crops.append(ensure_pil_rgb(crop))
            search_boxes_crop_xyxy.append(box_crop_xyxy)
            search_crop_infos.append(crop_info)
            search_reference_boxes_xywh.append(ref_box_xywh)
            search_noise_flags.append(noise_flag)
            search_template_crops.append(ensure_pil_rgb(upd_crop))

        template_tensor, search_seq_tensor, search_template_seq_tensor = self._apply_sequence_transforms(
            template_crops=template_crops,
            search_crops=search_crops,
            search_template_crops=search_template_crops,
        )

        template_boxes_norm = [
            xyxy_to_cxcywh_norm(box_xyxy, self.template_size)
            for box_xyxy in template_boxes_crop_xyxy
        ]
        search_boxes_norm = [
            xyxy_to_cxcywh_norm(box_xyxy, self.search_size)
            for box_xyxy in search_boxes_crop_xyxy
        ]

        template_bbox_xyxy_tensor = torch.tensor(
            np.stack(template_boxes_crop_xyxy, axis=0), dtype=torch.float32
        )
        template_bbox_tensor = torch.tensor(
            np.stack(template_boxes_norm, axis=0), dtype=torch.float32
        )

        search_bbox_xyxy_seq = torch.tensor(
            np.stack(search_boxes_crop_xyxy, axis=0), dtype=torch.float32
        )
        search_bbox_seq = torch.tensor(
            np.stack(search_boxes_norm, axis=0), dtype=torch.float32
        )

        valid_seq = torch.ones((self.sequence_length, 1), dtype=torch.float32)

        search_reference_bbox_seq = torch.tensor(
            np.stack(search_reference_boxes_xywh, axis=0), dtype=torch.float32
        )
        search_gt_bbox_xywh_seq = torch.tensor(
            np.stack(search_boxes_xywh, axis=0), dtype=torch.float32
        )
        search_noise_applied_seq = torch.tensor(
            np.array(search_noise_flags, dtype=np.float32).reshape(-1, 1),
            dtype=torch.float32,
        )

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

        if self.num_templates == 1:
            template_bbox_out = template_bbox_tensor[0]
            template_bbox_xyxy_out = template_bbox_xyxy_tensor[0]
            template_index_out = torch.tensor(template_indices[0], dtype=torch.long)
        else:
            template_bbox_out = template_bbox_tensor
            template_bbox_xyxy_out = template_bbox_xyxy_tensor
            template_index_out = torch.tensor(template_indices, dtype=torch.long)

        search_last = search_seq_tensor[-1]
        search_bbox_last = search_bbox_seq[-1]
        search_bbox_xyxy_last = search_bbox_xyxy_seq[-1]
        search_index_last = torch.tensor(search_indices[-1], dtype=torch.long)

        sample = {
            # main sequence outputs
            "template": template_tensor,
            "search_seq": search_seq_tensor,
            "search_bbox_seq": search_bbox_seq,
            "search_bbox_xyxy_seq": search_bbox_xyxy_seq,
            "search_template_seq": search_template_seq_tensor,
            "valid_seq": valid_seq,

            # compatibility outputs (last step)
            "search": search_last,
            "search_bbox": search_bbox_last,
            "search_bbox_xyxy": search_bbox_xyxy_last,

            "template_bbox": template_bbox_out,
            "template_bbox_xyxy": template_bbox_xyxy_out,

            "template_index": template_index_out,
            "search_index": search_index_last,

            "template_indices": torch.tensor(template_indices, dtype=torch.long),
            "search_indices": torch.tensor(search_indices, dtype=torch.long),

            "sequence_name": seq.name,

            "valid": torch.tensor([1.0], dtype=torch.float32),
            "absence": torch.tensor([float(seq.absence[search_indices[-1]])], dtype=torch.float32),
            "cover": torch.tensor([float(seq.cover[search_indices[-1]])], dtype=torch.float32),
            "cut_by_image": torch.tensor([float(seq.cut_by_image[search_indices[-1]])], dtype=torch.float32),

            "absence_seq": absence_seq,
            "cover_seq": cover_seq,
            "cut_by_image_seq": cut_by_image_seq,

            "template_crop_info": template_crop_infos,
            "search_crop_info": search_crop_infos,

            "search_reference_bbox": search_reference_bbox_seq[-1],
            "search_gt_bbox_xywh": search_gt_bbox_xywh_seq[-1],
            "search_noise_applied": search_noise_applied_seq[-1],

            "search_reference_bbox_seq": search_reference_bbox_seq,
            "search_gt_bbox_xywh_seq": search_gt_bbox_xywh_seq,
            "search_noise_applied_seq": search_noise_applied_seq,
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
            f"Failed to build sample after {self.max_retry} retries. "
            f"Last error: {last_error}"
        )


def build_tracking_dataset(cfg, split: str = "train", transform=None, normalize: bool = True):
    return GOT10KTrackingDataset(
        cfg=cfg,
        split=split,
        transform=transform,
        normalize=normalize,
    )


if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.dirname(__file__))
    if ROOT not in sys.path:
        sys.path.append(ROOT)

    from torch.utils.data import DataLoader
    from configs.default import get_config
    from datasets.transforms import build_train_transforms, build_eval_transforms

    cfg = get_config()

    print("\n=== Dataset test: no transform, normalize=True ===")
    dataset_plain = GOT10KTrackingDataset(cfg, split="train", transform=None, normalize=True)
    sample_plain = dataset_plain[0]

    print("Single sample (plain)")
    print("  sequence_name             :", sample_plain["sequence_name"])
    print("  template shape            :", sample_plain["template"].shape)
    print("  search_seq shape          :", sample_plain["search_seq"].shape)
    print("  search_template_seq shape :", sample_plain["search_template_seq"].shape)
    print("  search_bbox_seq shape     :", sample_plain["search_bbox_seq"].shape)
    print("  valid_seq shape           :", sample_plain["valid_seq"].shape)
    print("  template_indices          :", sample_plain["template_indices"])
    print("  search_indices            :", sample_plain["search_indices"])

    loader_plain = DataLoader(
        dataset_plain,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=0,
    )
    batch_plain = next(iter(loader_plain))

    print("\nBatch (plain)")
    print("  template shape              :", batch_plain["template"].shape)
    print("  search_seq shape            :", batch_plain["search_seq"].shape)
    print("  search_template_seq shape   :", batch_plain["search_template_seq"].shape)
    print("  search_bbox_seq shape       :", batch_plain["search_bbox_seq"].shape)
    print("  valid_seq shape             :", batch_plain["valid_seq"].shape)

    print("\n=== Dataset test: train transform, normalize=False ===")
    train_tf = build_train_transforms(cfg)
    dataset_train_tf = GOT10KTrackingDataset(
        cfg,
        split="train",
        transform=train_tf,
        normalize=False,
    )
    sample_tf = dataset_train_tf[0]

    print("Single sample (train_tf)")
    print("  sequence_name             :", sample_tf["sequence_name"])
    print("  template shape            :", sample_tf["template"].shape)
    print("  search_seq shape          :", sample_tf["search_seq"].shape)
    print("  search_template_seq shape :", sample_tf["search_template_seq"].shape)
    print("  search_noise_applied_seq  :", sample_tf["search_noise_applied_seq"].squeeze(-1))

    print("\n=== Dataset test: eval transform, normalize=False ===")
    eval_tf = build_eval_transforms(cfg)
    dataset_eval_tf = GOT10KTrackingDataset(
        cfg,
        split="val",
        transform=eval_tf,
        normalize=False,
    )
    sample_eval = dataset_eval_tf[0]

    print("Single sample (eval_tf)")
    print("  sequence_name             :", sample_eval["sequence_name"])
    print("  template shape            :", sample_eval["template"].shape)
    print("  search_seq shape          :", sample_eval["search_seq"].shape)
    print("  search_template_seq shape :", sample_eval["search_template_seq"].shape)
    print("  search_noise_applied_seq  :", sample_eval["search_noise_applied_seq"].squeeze(-1))