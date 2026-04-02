import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


def xywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.float32)
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w * 0.5
    cy = y1 + h * 0.5
    return np.array([cx, cy, w, h], dtype=np.float32)


def read_image(path: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    img = np.array(img)
    img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return img


def safe_read_txt_ints(path: str) -> Optional[np.ndarray]:
    if not os.path.isfile(path):
        return None
    vals = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s == "":
                continue
            try:
                vals.append(int(float(s)))
            except ValueError:
                vals.append(0)
    if len(vals) == 0:
        return None
    return np.array(vals, dtype=np.int64)


def safe_read_gt(path: str) -> np.ndarray:
    """
    GOT-10k groundtruth.txt:
    each line: x,y,w,h
    """
    boxes = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip().replace("\t", ",")
            if s == "":
                continue
            parts = [p for p in s.split(",") if p != ""]
            if len(parts) < 4:
                raise ValueError(f"Invalid GT line in {path}: {line}")
            x, y, w, h = map(float, parts[:4])
            boxes.append([x, y, w, h])
    arr = np.array(boxes, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"groundtruth format error: {path}")
    return arr


class GOT10kTrackingDataset(Dataset):
    """
    GOT-10k 전용 SMTrack-style dataset
    - 4 templates + 1 search
    - template/search crop
    - bbox parsing
    - sequence/frame sampling

    반환:
    {
        "templates": [Nt, 3, Ht, Wt],
        "template_boxes": [Nt, 4],  # normalized xyxy in template crop
        "search": [3, Hs, Ws],
        "search_box": [4],          # normalized xyxy in search crop
        "sequence_name": str,
        "template_indices": [Nt],
        "search_index": int
    }
    """

    def __init__(
        self,
        root_dir: str = r"E:\SMTrack\data\GOT10K",
        split: str = "train",
        num_templates: int = 4,
        template_size: int = 128,
        search_size: int = 256,
        template_area_factor: float = 2.0,
        search_area_factor: float = 4.0,
        samples_per_epoch: int = 60000,
        max_frame_gap: int = 100,
        min_frame_gap: int = 1,
        use_visibility_filter: bool = True,
        min_box_size: float = 4.0,
        train: bool = True,
        horizontal_flip_prob: float = 0.0,
        brightness_jitter_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.split = split
        self.num_templates = num_templates
        self.template_size = template_size
        self.search_size = search_size
        self.template_area_factor = template_area_factor
        self.search_area_factor = search_area_factor
        self.samples_per_epoch = samples_per_epoch
        self.max_frame_gap = max_frame_gap
        self.min_frame_gap = min_frame_gap
        self.use_visibility_filter = use_visibility_filter
        self.min_box_size = min_box_size
        self.train = train
        self.horizontal_flip_prob = horizontal_flip_prob
        self.brightness_jitter_prob = brightness_jitter_prob

        split_dir = self.root_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split dir not found: {split_dir}")

        self.sequences = self._build_sequence_index(split_dir)
        if len(self.sequences) == 0:
            raise RuntimeError(f"No valid GOT-10k sequences found in {split_dir}")

        print(f"[tracking_dataset.py] split={split}, num_sequences={len(self.sequences)}")

    def _build_sequence_index(self, split_dir: Path) -> List[Dict[str, Any]]:
        sequences: List[Dict[str, Any]] = []

        for seq_dir in sorted(split_dir.iterdir()):
            if not seq_dir.is_dir():
                continue

            gt_path = seq_dir / "groundtruth.txt"
            if not gt_path.exists():
                continue

            frame_paths = sorted(seq_dir.glob("*.jpg"))
            if len(frame_paths) == 0:
                frame_paths = sorted(seq_dir.glob("*.png"))
            if len(frame_paths) == 0:
                continue

            boxes_xywh = safe_read_gt(str(gt_path))
            n = min(len(frame_paths), len(boxes_xywh))
            if n < self.num_templates + 1:
                continue

            frame_paths = frame_paths[:n]
            boxes_xywh = boxes_xywh[:n]

            absence = safe_read_txt_ints(str(seq_dir / "absence.label"))
            cover = safe_read_txt_ints(str(seq_dir / "cover.label"))
            cut_by_image = safe_read_txt_ints(str(seq_dir / "cut_by_image.label"))

            valid = np.ones(n, dtype=bool)

            # 박스 최소 크기
            valid &= (boxes_xywh[:, 2] >= self.min_box_size) & (boxes_xywh[:, 3] >= self.min_box_size)

            if self.use_visibility_filter:
                if absence is not None and len(absence) >= n:
                    valid &= (absence[:n] == 0)
                if cut_by_image is not None and len(cut_by_image) >= n:
                    valid &= (cut_by_image[:n] == 0)
                # cover는 0~8 계열인 경우가 많아 완전 가림만 약하게 거를 수 있음
                if cover is not None and len(cover) >= n:
                    valid &= (cover[:n] > 0)

            valid_indices = np.where(valid)[0]
            if len(valid_indices) < self.num_templates + 1:
                continue

            sequences.append(
                {
                    "name": seq_dir.name,
                    "dir": str(seq_dir),
                    "frames": [str(p) for p in frame_paths],
                    "boxes_xywh": boxes_xywh,
                    "valid_mask": valid,
                    "valid_indices": valid_indices,
                }
            )
        return sequences

    def __len__(self) -> int:
        # video dataset는 sequence 수보다 epoch sample 수 기준으로 쓰는 편이 편함
        return self.samples_per_epoch

    def _sample_sequence(self) -> Dict[str, Any]:
        return random.choice(self.sequences)

    def _sample_frame_indices(self, seq: Dict[str, Any]) -> Tuple[List[int], int]:
        valid_indices = seq["valid_indices"]

        for _ in range(100):
            search_idx = int(random.choice(valid_indices))

            candidate_templates = valid_indices[
                (valid_indices < search_idx - self.min_frame_gap + 1)
                & (valid_indices >= max(0, search_idx - self.max_frame_gap))
            ]

            if len(candidate_templates) >= self.num_templates:
                template_indices = sorted(
                    random.sample(candidate_templates.tolist(), self.num_templates)
                )
                if template_indices[-1] < search_idx:
                    return template_indices, search_idx

        # fallback: 가장 뒤를 search로 두고 앞에서 템플릿 샘플
        valid_list = valid_indices.tolist()
        if len(valid_list) < self.num_templates + 1:
            raise RuntimeError(f"Not enough valid frames in sequence: {seq['name']}")
        search_idx = valid_list[-1]
        template_indices = sorted(valid_list[-(self.num_templates + 1):-1])
        return template_indices, search_idx

    def _apply_aug(
        self,
        patch: torch.Tensor,
        box_xyxy_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.train:
            return patch, box_xyxy_norm

        # horizontal flip
        if self.horizontal_flip_prob > 0 and random.random() < self.horizontal_flip_prob:
            patch = torch.flip(patch, dims=[2])
            x1, y1, x2, y2 = box_xyxy_norm.tolist()
            box_xyxy_norm = torch.tensor(
                [1.0 - x2, y1, 1.0 - x1, y2],
                dtype=torch.float32,
            )

        # brightness jitter
        if self.brightness_jitter_prob > 0 and random.random() < self.brightness_jitter_prob:
            scale = 0.85 + random.random() * 0.30
            patch = (patch * scale).clamp(0.0, 1.0)

        return patch, box_xyxy_norm

    def _crop_and_resize(
        self,
        image: torch.Tensor,
        box_xywh: np.ndarray,
        area_factor: float,
        out_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        image: [3, H, W]
        box_xywh: original image coordinates
        return:
            patch [3, out_size, out_size]
            gt box normalized xyxy in crop
        """
        _, H, W = image.shape
        box_xyxy = xywh_to_xyxy(box_xywh)
        cx, cy, bw, bh = xyxy_to_cxcywh(box_xyxy)

        crop_w = max(2.0, bw * area_factor)
        crop_h = max(2.0, bh * area_factor)

        x1 = cx - crop_w * 0.5
        y1 = cy - crop_h * 0.5
        x2 = cx + crop_w * 0.5
        y2 = cy + crop_h * 0.5

        x1i = int(np.floor(x1))
        y1i = int(np.floor(y1))
        x2i = int(np.ceil(x2))
        y2i = int(np.ceil(y2))

        pad_l = max(0, -x1i)
        pad_t = max(0, -y1i)
        pad_r = max(0, x2i - W)
        pad_b = max(0, y2i - H)

        if pad_l > 0 or pad_t > 0 or pad_r > 0 or pad_b > 0:
            image = F.pad(image, (pad_l, pad_r, pad_t, pad_b), mode="replicate")

        x1i += pad_l
        x2i += pad_l
        y1i += pad_t
        y2i += pad_t

        patch = image[:, y1i:y2i, x1i:x2i]
        patch = F.interpolate(
            patch.unsqueeze(0),
            size=(out_size, out_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        gt_x1 = (box_xyxy[0] - x1) / crop_w
        gt_y1 = (box_xyxy[1] - y1) / crop_h
        gt_x2 = (box_xyxy[2] - x1) / crop_w
        gt_y2 = (box_xyxy[3] - y1) / crop_h

        gt = torch.tensor([gt_x1, gt_y1, gt_x2, gt_y2], dtype=torch.float32)
        gt = gt.clamp(0.0, 1.0)
        return patch, gt

    def __getitem__(self, index: int) -> Dict[str, Any]:
        seq = self._sample_sequence()
        template_indices, search_idx = self._sample_frame_indices(seq)

        templates = []
        template_boxes = []

        for idx in template_indices:
            img = read_image(seq["frames"][idx])
            box = seq["boxes_xywh"][idx]
            patch, gt = self._crop_and_resize(
                image=img,
                box_xywh=box,
                area_factor=self.template_area_factor,
                out_size=self.template_size,
            )
            patch, gt = self._apply_aug(patch, gt)
            templates.append(patch)
            template_boxes.append(gt)

        img = read_image(seq["frames"][search_idx])
        box = seq["boxes_xywh"][search_idx]
        search_patch, search_gt = self._crop_and_resize(
            image=img,
            box_xywh=box,
            area_factor=self.search_area_factor,
            out_size=self.search_size,
        )
        search_patch, search_gt = self._apply_aug(search_patch, search_gt)

        sample = {
            "templates": torch.stack(templates, dim=0),          # [Nt, 3, Ht, Wt]
            "template_boxes": torch.stack(template_boxes, dim=0),# [Nt, 4]
            "search": search_patch,                              # [3, Hs, Ws]
            "search_box": search_gt,                             # [4]
            "sequence_name": seq["name"],
            "template_indices": torch.tensor(template_indices, dtype=torch.long),
            "search_index": torch.tensor(search_idx, dtype=torch.long),
        }
        return sample


def build_got10k_smtrack_dataset(
    variant: str = "SMTrack-M256",
    root_dir: str = r"E:\SMTrack\data\GOT10K",
    split: str = "train",
    samples_per_epoch: int = 60000,
    train: bool = True,
) -> GOT10kTrackingDataset:
    """
    논문 crop 세팅:
    - S256: template/search 모두 4.0
    - M256/M384: template 2.0, search 4.0
    """
    if variant == "SMTrack-S256":
        template_size = 256
        search_size = 256
        template_area_factor = 4.0
        search_area_factor = 4.0
    elif variant == "SMTrack-M256":
        template_size = 128
        search_size = 256
        template_area_factor = 2.0
        search_area_factor = 4.0
    elif variant == "SMTrack-M384":
        template_size = 192
        search_size = 384
        template_area_factor = 2.0
        search_area_factor = 4.0
    else:
        raise ValueError(f"Unknown variant: {variant}")

    ds = GOT10kTrackingDataset(
        root_dir=root_dir,
        split=split,
        num_templates=4,
        template_size=template_size,
        search_size=search_size,
        template_area_factor=template_area_factor,
        search_area_factor=search_area_factor,
        samples_per_epoch=samples_per_epoch,
        max_frame_gap=100,
        min_frame_gap=1,
        use_visibility_filter=True,
        min_box_size=4.0,
        train=train,
        horizontal_flip_prob=0.0,     # bbox 뒤집기 디버깅 전에는 0 추천
        brightness_jitter_prob=0.0,
    )
    return ds


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    root_dir = r"E:\SMTrack\data\GOT10K"

    ds = build_got10k_smtrack_dataset(
        variant="SMTrack-M256",
        root_dir=root_dir,
        split="train",
        samples_per_epoch=1000,
        train=True,
    )

    print("[tracking_dataset.py] dataset length:", len(ds))

    item = ds[0]
    print("[tracking_dataset.py] one sample sequence:", item["sequence_name"])
    print("[tracking_dataset.py] templates shape:", item["templates"].shape)
    print("[tracking_dataset.py] template_boxes shape:", item["template_boxes"].shape)
    print("[tracking_dataset.py] search shape:", item["search"].shape)
    print("[tracking_dataset.py] search_box:", item["search_box"])
    print("[tracking_dataset.py] template indices:", item["template_indices"])
    print("[tracking_dataset.py] search index:", item["search_index"])

    loader = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    print("[tracking_dataset.py] batch templates:", batch["templates"].shape)
    print("[tracking_dataset.py] batch template_boxes:", batch["template_boxes"].shape)
    print("[tracking_dataset.py] batch search:", batch["search"].shape)
    print("[tracking_dataset.py] batch search_box:", batch["search_box"].shape)
    print("[tracking_dataset.py] batch sequence names:", batch["sequence_name"])