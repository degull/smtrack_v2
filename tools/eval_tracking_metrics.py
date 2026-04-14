# tools/eval_tracking_metrics.py

from __future__ import annotations
import os
import sys
import json
from typing import List

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from configs.default import get_config
from models.smtrack_sair import build_smtrack_sair_from_config


# =========================
# Utils
# =========================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def ensure_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    img = ensure_rgb(img)
    arr = np.array(img, dtype=np.float32) / 255.0

    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]

    arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr)


def normalize(x: torch.Tensor, mean, std) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(3, 1, 1)
    return (x - mean_t) / std_t


def xywh_to_xyxy(box) -> np.ndarray:
    x, y, w, h = box
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_xywh(box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


def iou(box1, box2) -> float:
    a = xywh_to_xyxy(box1)
    b = xywh_to_xyxy(box2)

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area2 = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def list_sequence_dirs(split_dir: str) -> List[str]:
    """
    list.txt 같은 파일이 섞여 있어도 폴더만 반환
    """
    seqs = sorted(
        [
            d for d in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, d))
        ]
    )
    return seqs


def list_jpg_files(seq_dir: str) -> List[str]:
    return sorted([x for x in os.listdir(seq_dir) if x.lower().endswith(".jpg")])


# =========================
# Tracker
# =========================
class Tracker:
    def __init__(self, cfg, ckpt, device):
        self.device = device
        self.cfg = cfg

        self.model = build_smtrack_sair_from_config(cfg).to(device)
        self.model.eval()

        ckpt_data = torch.load(ckpt, map_location="cpu")
        if isinstance(ckpt_data, dict) and "model" in ckpt_data:
            state_dict = ckpt_data["model"]
        else:
            state_dict = ckpt_data

        self.model.load_state_dict(state_dict, strict=False)

        self.mean = cfg.data.mean
        self.std = cfg.data.std

        self.template_size = cfg.model.template_size
        self.search_size = cfg.model.search_size

        self.num_templates = cfg.data.num_templates

        self.template_memory = []
        self.prev_box = None
        self.h_prev = None

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        x = pil_to_tensor(img)
        x = normalize(x, self.mean, self.std)
        return x.unsqueeze(0).to(self.device)

    def make_template_tensor(self) -> torch.Tensor:
        if len(self.template_memory) == 0:
            raise RuntimeError("template_memory is empty")

        if len(self.template_memory) == 1:
            return self.template_memory[0]

        # [1, T, 3, H, W]
        return torch.stack(self.template_memory, dim=1)

    def initialize(self, img: Image.Image, box) -> None:
        img = ensure_rgb(img)
        self.prev_box = np.array(box, dtype=np.float32)

        template = self.preprocess(img)
        self.template_memory = [template for _ in range(self.num_templates)]
        self.h_prev = None

    @torch.no_grad()
    def track(self, img: Image.Image):
        img = ensure_rgb(img)

        template = self.make_template_tensor()
        search = self.preprocess(img)

        try:
            out = self.model(
                template=template,
                search=search,
                h_prev_list=self.h_prev,
                return_aux=False,
            )
        except Exception:
            return self.prev_box, 0.0

        pred_box = out["pred_boxes"][0].detach().cpu().numpy().astype(np.float32)
        score = float(out["pred_scores"][0].sigmoid().item())

        if not np.isfinite(pred_box).all():
            return self.prev_box, 0.0

        self.prev_box = pred_box
        self.h_prev = out.get("h_next_list", None)

        return pred_box, score


# =========================
# Evaluation
# =========================
def evaluate(cfg, ckpt: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tracker = Tracker(cfg, ckpt, device)

    split_dir = os.path.join(cfg.data.data_root, cfg.data.val_split)
    seqs = list_sequence_dirs(split_dir)

    save_root = os.path.join(cfg.test.save_dir, "eval_val")
    result_dir = os.path.join(save_root, "results")

    ensure_dir(save_root)
    ensure_dir(result_dir)

    all_ious = []

    print(f"[Device] {device}")
    print(f"[Split Dir] {split_dir}")
    print(f"[Sequences] {len(seqs)}")

    for i, seq in enumerate(seqs, start=1):
        seq_dir = os.path.join(split_dir, seq)
        imgs = list_jpg_files(seq_dir)

        gt_path = os.path.join(seq_dir, "groundtruth.txt")
        if (not os.path.isfile(gt_path)) or len(imgs) == 0:
            print(f"[Skip] {seq} | missing images or groundtruth")
            continue

        gt = np.loadtxt(gt_path, delimiter=",", dtype=np.float32)
        if gt.ndim == 1:
            gt = gt.reshape(1, -1)

        num_frames = min(len(imgs), len(gt))
        if num_frames < 2:
            print(f"[Skip] {seq} | too few frames")
            continue

        imgs = imgs[:num_frames]
        gt = gt[:num_frames]

        first_img = Image.open(os.path.join(seq_dir, imgs[0]))
        tracker.initialize(first_img, gt[0])

        seq_ious = []

        for f in range(1, len(imgs)):
            img = Image.open(os.path.join(seq_dir, imgs[f]))

            try:
                pred, _ = tracker.track(img)
            except Exception:
                pred = tracker.prev_box

            iou_val = iou(pred, gt[f])
            seq_ious.append(iou_val)
            all_ious.append(iou_val)

        AO = float(np.mean(seq_ious)) if len(seq_ious) > 0 else 0.0
        SR05 = float(np.mean(np.array(seq_ious) >= 0.5)) if len(seq_ious) > 0 else 0.0
        SR075 = float(np.mean(np.array(seq_ious) >= 0.75)) if len(seq_ious) > 0 else 0.0

        print(
            f"[{seq}] AO={AO:.4f} | SR0.5={SR05:.4f} | "
            f"SR0.75={SR075:.4f} | Frames={len(imgs)}"
        )

        ensure_dir(result_dir)
        with open(os.path.join(result_dir, f"{seq}.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "AO": AO,
                    "SR05": SR05,
                    "SR075": SR075,
                    "Frames": int(len(imgs)),
                },
                f,
                indent=2,
            )

    final_ao = float(np.mean(all_ious)) if len(all_ious) > 0 else 0.0
    final_sr05 = float(np.mean(np.array(all_ious) >= 0.5)) if len(all_ious) > 0 else 0.0
    final_sr075 = float(np.mean(np.array(all_ious) >= 0.75)) if len(all_ious) > 0 else 0.0

    print("=" * 60)
    print("FINAL")
    print("AO:", final_ao)
    print("SR0.5:", final_sr05)
    print("SR0.75:", final_sr075)

    with open(os.path.join(save_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "AO": final_ao,
                "SR0.5": final_sr05,
                "SR0.75": final_sr075,
                "num_sequences": len(seqs),
            },
            f,
            indent=2,
        )


# =========================
# Main
# =========================
if __name__ == "__main__":
    cfg = get_config()

    ckpt = os.path.join(
        cfg.train.output_dir,
        cfg.train.exp_name,
        "checkpoints",
        "best.pth",
    )

    evaluate(cfg, ckpt)