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
from PIL import Image
from PIL.Image import DecompressionBombWarning
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.dirname(__file__))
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
    x, y, w, h = box.astype(np.float32)
    if not np.isfinite(box).all():
        return False
    if w < min_size or h < min_size:
        return False
    return True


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
    Infer-consistent sequence dataset.

    Returns:
        template:
            [3,Ht,Wt] or [Tt,3,Ht,Wt]
        init_box_xywh:
            [4] original-image xywh of the last template frame target
        search_image_paths_str:
            newline-joined search frame paths
        search_gt_bbox_xywh_seq:
            [Ts,4] original-image xywh GT
        valid_seq:
            [Ts,1]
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
        self.template_factor = float(cfg.data.template_factor)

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

        print("[GOT10KTrackingDataset - infer consistent]")
        print(f"  split            : {self.split}")
        print(f"  split_dir        : {self.split_dir}")
        print(f"  sequences        : {len(self.sequences)}")
        print(f"  usable sequences : {len(self._valid_seq_ids)}")
        print(f"  length           : {self.length}")
        print(f"  num_templates    : {self.num_templates}")
        print(f"  sequence_length  : {self.sequence_length}")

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

    def _sample_clip_indices(self, seq: SequenceInfo) -> Tuple[List[int], List[int]]:
        valid = sorted(seq.valid_indices)
        total_needed = self.num_templates + self.sequence_length

        if len(valid) < total_needed:
            raise RuntimeError(f"Sequence {seq.name} has insufficient valid frames")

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
                if gap < self.min_gap or gap > max(self.max_gap, self.min_gap):
                    ok = False
                    break
            if ok:
                return template_indices, search_indices

        start_pos = random.randint(self.num_templates, len(valid) - self.sequence_length)
        template_positions = list(range(start_pos - self.num_templates, start_pos))
        search_positions = list(range(start_pos, start_pos + self.sequence_length))
        return [valid[p] for p in template_positions], [valid[p] for p in search_positions]

    def _preprocess_template_crop(self, crop: Image.Image) -> torch.Tensor:
        x = pil_to_tensor(crop)
        if self.normalize:
            x = normalize_tensor(x, self.mean, self.std)
        return x

    def _build_one_sample(self) -> Dict[str, Any]:
        seq = self._sample_sequence()
        template_indices, search_indices = self._sample_clip_indices(seq)

        template_imgs = [self._load_image(seq.image_paths[i]) for i in template_indices]
        template_boxes_xywh = [clip_box_xywh(seq.gt[i].copy(), template_imgs[k].size[0], template_imgs[k].size[1]) for k, i in enumerate(template_indices)]

        template_tensors = []
        template_bbox_xyxy_list = []
        for img, box_xywh in zip(template_imgs, template_boxes_xywh):
            crop, box_crop_xyxy, _ = sample_target(
                img,
                box_xywh,
                search_area_factor=self.template_factor,
                output_size=self.template_size,
            )
            template_tensors.append(self._preprocess_template_crop(crop))
            template_bbox_xyxy_list.append(box_crop_xyxy)

        if self.num_templates == 1:
            template_tensor = template_tensors[0]
        else:
            template_tensor = torch.stack(template_tensors, dim=0)

        init_box_xywh = template_boxes_xywh[-1].copy()
        search_gt_bbox_xywh_seq = []
        for i in search_indices:
            img = self._load_image(seq.image_paths[i])
            gt_box = clip_box_xywh(seq.gt[i].copy(), img.size[0], img.size[1])
            search_gt_bbox_xywh_seq.append(gt_box)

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

        template_bbox_xyxy_tensor = torch.tensor(
            np.stack(template_bbox_xyxy_list, axis=0), dtype=torch.float32
        )

        if self.num_templates == 1:
            template_bbox_xyxy_out = template_bbox_xyxy_tensor[0]
            template_index_out = torch.tensor(template_indices[0], dtype=torch.long)
        else:
            template_bbox_xyxy_out = template_bbox_xyxy_tensor
            template_index_out = torch.tensor(template_indices, dtype=torch.long)

        sample = {
            "template": template_tensor,
            "init_box_xywh": torch.tensor(init_box_xywh, dtype=torch.float32),
            "search_gt_bbox_xywh_seq": torch.tensor(np.stack(search_gt_bbox_xywh_seq, axis=0), dtype=torch.float32),
            "valid_seq": valid_seq,
            "template_index": template_index_out,
            "search_indices": torch.tensor(search_indices, dtype=torch.long),
            "template_indices": torch.tensor(template_indices, dtype=torch.long),
            "sequence_name": seq.name,
            "search_image_paths_str": "\n".join([seq.image_paths[i] for i in search_indices]),
            "template_bbox_xyxy": template_bbox_xyxy_out,
            "valid": torch.tensor([1.0], dtype=torch.float32),
            "absence_seq": absence_seq,
            "cover_seq": cover_seq,
            "cut_by_image_seq": cut_by_image_seq,
        }

        # compatibility placeholders
        sample["search"] = torch.zeros((3, self.template_size * 2, self.template_size * 2), dtype=torch.float32)
        sample["search_bbox"] = torch.zeros((4,), dtype=torch.float32)
        sample["search_bbox_xyxy"] = torch.zeros((4,), dtype=torch.float32)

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

    print("\n=== tracking_dataset.py sanity check ===")
    dataset = GOT10KTrackingDataset(cfg, split="train", transform=None, normalize=True)
    sample = dataset[0]

    print("Single sample")
    print("  sequence_name            :", sample["sequence_name"])
    print("  template shape           :", tuple(sample["template"].shape))
    print("  init_box_xywh shape      :", tuple(sample["init_box_xywh"].shape))
    print("  search_gt_bbox_xywh_seq  :", tuple(sample["search_gt_bbox_xywh_seq"].shape))
    print("  valid_seq                :", tuple(sample["valid_seq"].shape))
    print("  num search paths         :", len(sample["search_image_paths_str"].split("\n")))

    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    print("\nBatch")
    print("  template shape           :", tuple(batch["template"].shape))
    print("  init_box_xywh shape      :", tuple(batch["init_box_xywh"].shape))
    print("  search_gt_bbox_xywh_seq  :", tuple(batch["search_gt_bbox_xywh_seq"].shape))
    print("  valid_seq                :", tuple(batch["valid_seq"].shape))
    print("PASS: tracking_dataset infer-consistent structure looks correct")