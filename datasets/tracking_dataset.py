# datasets/tracking_dataset.py

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """
    PIL Image -> float tensor [C, H, W] in [0, 1]
    """
    arr = np.array(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    return torch.from_numpy(arr)


def normalize_tensor(
    x: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> torch.Tensor:
    """
    x: [3, H, W]
    """
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x - mean_t) / std_t


def load_text_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def load_bbox_txt(path: str) -> np.ndarray:
    """
    GOT-10K groundtruth.txt
    Each line: x,y,w,h
    """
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
    """
    Loads one scalar per line. If file missing, fills default.
    """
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


def sample_target(
    image: Image.Image,
    bbox_xywh: np.ndarray,
    search_area_factor: float,
    output_size: int,
) -> Tuple[Image.Image, np.ndarray, Dict[str, float]]:
    """
    Simplified SiamFC-style crop.

    Args:
        image: PIL image
        bbox_xywh: [x, y, w, h] in original image pixel coordinates
        search_area_factor: template_factor or search_factor
        output_size: output crop size

    Returns:
        crop_pil: resized crop PIL image
        bbox_in_crop_xyxy: bbox in resized crop coordinates
        crop_info: dict with crop geometry
    """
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
        img_np = np.array(image)
        if img_np.ndim == 2:
            avg_chans = float(np.mean(img_np))
            padded = np.pad(
                img_np,
                ((top_pad, bottom_pad), (left_pad, right_pad)),
                mode="constant",
                constant_values=avg_chans,
            )
        else:
            avg_chans = tuple(np.mean(img_np, axis=(0, 1)).astype(np.uint8).tolist())
            padded = np.zeros(
                (
                    img_h + top_pad + bottom_pad,
                    img_w + left_pad + right_pad,
                    img_np.shape[2],
                ),
                dtype=np.uint8,
            )
            padded[:] = avg_chans
            padded[top_pad:top_pad + img_h, left_pad:left_pad + img_w] = img_np
        image_pad = Image.fromarray(padded)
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
    GOT-10K dataset for template-search pair training.

    Returns a dict:
        {
            "template": Tensor [3, template_size, template_size],
            "search": Tensor [3, search_size, search_size],
            "template_bbox": Tensor [4],       # normalized cxcywh in template crop
            "search_bbox": Tensor [4],         # normalized cxcywh in search crop
            "template_bbox_xyxy": Tensor [4],  # pixel xyxy in template crop
            "search_bbox_xyxy": Tensor [4],    # pixel xyxy in search crop
            "template_index": int,
            "search_index": int,
            "sequence_name": str,
            "valid": Tensor [1],
            "absence": Tensor [1],
            "cover": Tensor [1],
            "cut_by_image": Tensor [1],
        }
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

        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        self.sequences = self._build_sequences()
        if len(self.sequences) == 0:
            raise RuntimeError(f"No valid sequences found in {self.split_dir}")

        self._valid_seq_ids = [
            i for i, seq in enumerate(self.sequences) if len(seq.valid_indices) >= 2
        ]
        if len(self._valid_seq_ids) == 0:
            raise RuntimeError(f"No sequences with >=2 valid frames found in {self.split_dir}")

        print(f"[GOT10KTrackingDataset]")
        print(f"  split           : {self.split}")
        print(f"  split_dir       : {self.split_dir}")
        print(f"  sequences       : {len(self.sequences)}")
        print(f"  usable sequences: {len(self._valid_seq_ids)}")
        print(f"  dataset length  : {self.length}")
        print(f"  transform       : {self.transform}")
        print(f"  normalize       : {self.normalize}")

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

    def _sample_frame_pair(self, seq: SequenceInfo) -> Tuple[int, int]:
        valid = seq.valid_indices
        if len(valid) < 2:
            raise RuntimeError(f"Sequence {seq.name} has fewer than 2 valid frames.")

        for _ in range(50):
            t_idx = random.choice(valid)

            low = max(0, t_idx - self.max_gap)
            high = min(len(seq.image_paths) - 1, t_idx + self.max_gap)

            candidates = [
                j for j in valid
                if low <= j <= high and abs(j - t_idx) >= self.min_gap
            ]
            if len(candidates) > 0:
                s_idx = random.choice(candidates)
                return t_idx, s_idx

        pair = random.sample(valid, 2)
        return pair[0], pair[1]

    def _load_image(self, path: str) -> Image.Image:
        return Image.open(path).convert("RGB")

    def _apply_transforms(
        self,
        template_img: Image.Image,
        search_img: Image.Image,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Priority:
            1) If transform is given, use transform(template_img, search_img)
            2) Else fallback to PIL->Tensor (+ optional normalize)
        """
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

        # Only apply dataset-side normalize if:
        #   - normalize=True
        #   - and no external transform is used
        if self.normalize and self.transform is None:
            template_t = normalize_tensor(template_t, self.mean, self.std)
            search_t = normalize_tensor(search_t, self.mean, self.std)

        return template_t, search_t

    def __getitem__(self, index: int) -> Dict[str, Any]:
        seq = self._sample_sequence()
        template_idx, search_idx = self._sample_frame_pair(seq)

        template_img = self._load_image(seq.image_paths[template_idx])
        search_img = self._load_image(seq.image_paths[search_idx])

        template_box_xywh = seq.gt[template_idx].copy()
        search_box_xywh = seq.gt[search_idx].copy()

        template_crop, template_box_crop_xyxy, template_crop_info = sample_target(
            template_img,
            template_box_xywh,
            search_area_factor=self.template_factor,
            output_size=self.template_size,
        )
        search_crop, search_box_crop_xyxy, search_crop_info = sample_target(
            search_img,
            search_box_xywh,
            search_area_factor=self.search_factor,
            output_size=self.search_size,
        )

        template_tensor, search_tensor = self._apply_transforms(template_crop, search_crop)

        template_box_norm = xyxy_to_cxcywh_norm(template_box_crop_xyxy, self.template_size)
        search_box_norm = xyxy_to_cxcywh_norm(search_box_crop_xyxy, self.search_size)

        sample = {
            "template": template_tensor,  # [3, Ht, Wt]
            "search": search_tensor,      # [3, Hs, Ws]

            "template_bbox": torch.tensor(template_box_norm, dtype=torch.float32),
            "search_bbox": torch.tensor(search_box_norm, dtype=torch.float32),

            "template_bbox_xyxy": torch.tensor(template_box_crop_xyxy, dtype=torch.float32),
            "search_bbox_xyxy": torch.tensor(search_box_crop_xyxy, dtype=torch.float32),

            "template_index": torch.tensor(template_idx, dtype=torch.long),
            "search_index": torch.tensor(search_idx, dtype=torch.long),

            "sequence_name": seq.name,

            "valid": torch.tensor([1.0], dtype=torch.float32),
            "absence": torch.tensor([float(seq.absence[search_idx])], dtype=torch.float32),
            "cover": torch.tensor([float(seq.cover[search_idx])], dtype=torch.float32),
            "cut_by_image": torch.tensor([float(seq.cut_by_image[search_idx])], dtype=torch.float32),

            "template_crop_info": template_crop_info,
            "search_crop_info": search_crop_info,
        }
        return sample


def build_tracking_dataset(cfg, split: str = "train", transform=None, normalize: bool = True):
    return GOT10KTrackingDataset(
        cfg=cfg,
        split=split,
        transform=transform,
        normalize=normalize,
    )


if __name__ == "__main__":
    import sys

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
    print("  sequence_name      :", sample_plain["sequence_name"])
    print("  template shape     :", sample_plain["template"].shape)
    print("  search shape       :", sample_plain["search"].shape)
    print("  template_bbox      :", sample_plain["template_bbox"])
    print("  search_bbox        :", sample_plain["search_bbox"])
    print("  template_bbox_xyxy :", sample_plain["template_bbox_xyxy"])
    print("  search_bbox_xyxy   :", sample_plain["search_bbox_xyxy"])
    print("  template_index     :", sample_plain["template_index"])
    print("  search_index       :", sample_plain["search_index"])

    loader_plain = DataLoader(
        dataset_plain,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=0,
    )
    batch_plain = next(iter(loader_plain))

    print("\nBatch (plain)")
    print("  template shape :", batch_plain["template"].shape)
    print("  search shape   :", batch_plain["search"].shape)
    print("  search_bbox    :", batch_plain["search_bbox"].shape)
    print("  template_bbox  :", batch_plain["template_bbox"].shape)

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
    print("  sequence_name  :", sample_tf["sequence_name"])
    print("  template shape :", sample_tf["template"].shape)
    print("  search shape   :", sample_tf["search"].shape)
    print("  template min/max:", sample_tf["template"].min().item(), sample_tf["template"].max().item())
    print("  search min/max  :", sample_tf["search"].min().item(), sample_tf["search"].max().item())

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
    print("  sequence_name  :", sample_eval["sequence_name"])
    print("  template shape :", sample_eval["template"].shape)
    print("  search shape   :", sample_eval["search"].shape)
    print("  template min/max:", sample_eval["template"].min().item(), sample_eval["template"].max().item())
    print("  search min/max  :", sample_eval["search"].min().item(), sample_eval["search"].max().item())