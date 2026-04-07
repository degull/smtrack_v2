# tools/test.py

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, Tuple

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from configs.default import get_config
from datasets.transforms import build_eval_transforms
from datasets.tracking_dataset import GOT10KTrackingDataset
from losses.tracking_loss import build_tracking_loss_from_config
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.bbox_ops import box_cxcywh_to_xyxy, matched_box_iou
from utils.misc import AverageMeter, compute_eta, ensure_dir, format_time, get_device, to_device


# =========================================================
# Utils
# =========================================================

def denormalize_image_tensor(
    x: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    x = x * std_t + mean_t
    return x.clamp(0.0, 1.0)


def tensor_to_pil_image(x: torch.Tensor) -> Image.Image:
    x = x.detach().cpu().clamp(0.0, 1.0)
    x = (x * 255.0).byte()
    x = x.permute(1, 2, 0).numpy()
    return Image.fromarray(x)


def cxcywh_norm_to_xyxy_pixel(box: torch.Tensor, size: int) -> torch.Tensor:
    box = box.unsqueeze(0)
    box_xyxy = box_cxcywh_to_xyxy(box) * size
    return box_xyxy.squeeze(0)


def draw_boxes_on_search_image(
    search_tensor: torch.Tensor,
    gt_box_norm: torch.Tensor,
    pred_box_norm: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    save_path: str,
    title_text: str = "",
) -> None:
    img = denormalize_image_tensor(search_tensor, mean, std)
    img_pil = tensor_to_pil_image(img)
    draw = ImageDraw.Draw(img_pil)

    size = img_pil.size[0]

    gt_xyxy = cxcywh_norm_to_xyxy_pixel(gt_box_norm.detach().cpu(), size)
    pred_xyxy = cxcywh_norm_to_xyxy_pixel(pred_box_norm.detach().cpu(), size)

    gt_xyxy = [float(v) for v in gt_xyxy.tolist()]
    pred_xyxy = [float(v) for v in pred_xyxy.tolist()]

    draw.rectangle(gt_xyxy, outline=(0, 255, 0), width=3)
    draw.rectangle(pred_xyxy, outline=(255, 0, 0), width=3)

    if title_text:
        draw.text((5, 5), title_text, fill=(255, 255, 0))

    img_pil.save(save_path)


def compute_batch_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
    target_xyxy = box_cxcywh_to_xyxy(target_boxes)
    return matched_box_iou(pred_xyxy, target_xyxy)


def load_checkpoint(model, checkpoint_path: str, device: torch.device):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        epoch = ckpt.get("epoch", None)
    else:
        model.load_state_dict(ckpt, strict=True)
        epoch = None
    return epoch, ckpt


# =========================================================
# Evaluation
# =========================================================

@torch.no_grad()
def evaluate(
    model,
    criterion,
    loader,
    device,
    cfg,
    split: str,
    vis_dir: str,
    max_vis_batches: int = 20,
):
    model.eval()

    loss_meter = AverageMeter("loss")
    cls_meter = AverageMeter("cls")
    l1_meter = AverageMeter("l1")
    giou_meter = AverageMeter("giou")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")

    start_time = time.time()
    num_batches = len(loader)

    saved_vis = 0

    for batch_idx, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)

        template = batch["template"]
        search = batch["search"]
        target_boxes = batch["search_bbox"]
        target_scores = torch.ones_like(batch["valid"])

        outputs = model(
            template=template,
            search=search,
            h_prev_list=None,
            return_aux=False,
        )

        pred_boxes = outputs["pred_boxes"]
        pred_scores = outputs["pred_scores"]

        loss, loss_dict = criterion(
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            target_boxes=target_boxes,
            target_scores=target_scores,
            return_aux=True,
        )

        iou = compute_batch_iou(pred_boxes, target_boxes)
        iou_mean = iou.mean().item()
        score_mean = pred_scores.sigmoid().mean().item()

        bs = template.shape[0]
        loss_meter.update(loss.item(), bs)
        cls_meter.update(loss_dict["loss_cls"].item(), bs)
        l1_meter.update(loss_dict["loss_l1"].item(), bs)
        giou_meter.update(loss_dict["loss_giou"].item(), bs)
        iou_meter.update(iou_mean, bs)
        score_meter.update(score_mean, bs)

        eta = compute_eta(start_time, batch_idx, num_batches)

        print(
            f"[{split.upper()}] "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"Cls {cls_meter.avg:.4f} | "
            f"L1 {l1_meter.avg:.4f} | "
            f"GIoU {giou_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"Score {score_meter.avg:.4f} | "
            f"ETA {eta}"
        )

        # lightweight visualization saving
        if saved_vis < max_vis_batches:
            ensure_dir(vis_dir)
            title = (
                f"{split} B{batch_idx:04d} "
                f"IoU={float(iou[0].item()):.3f} "
                f"Score={float(pred_scores[0].sigmoid().item()):.3f}"
            )
            save_path = os.path.join(vis_dir, f"{split}_batch_{batch_idx:04d}.jpg")
            draw_boxes_on_search_image(
                search_tensor=search[0].detach().cpu(),
                gt_box_norm=target_boxes[0].detach().cpu(),
                pred_box_norm=pred_boxes[0].detach().cpu(),
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
            )
            saved_vis += 1

    stats = {
        "loss": loss_meter.avg,
        "cls": cls_meter.avg,
        "l1": l1_meter.avg,
        "giou": giou_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "num_batches": num_batches,
    }
    return stats


# =========================================================
# Main
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint path")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--save_vis", action="store_true")
    parser.add_argument("--max_vis_batches", type=int, default=20)
    parser.add_argument("--output_subdir", type=str, default="eval")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = get_config()

    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.train.num_workers = args.num_workers

    device = get_device()
    print(f"[Device] {device}")

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    eval_dir = os.path.join(exp_dir, args.output_subdir, args.split)
    vis_dir = os.path.join(eval_dir, "visualizations")
    ensure_dir(eval_dir)
    if args.save_vis:
        ensure_dir(vis_dir)

    # checkpoint path
    checkpoint_path = args.checkpoint.strip()
    if checkpoint_path == "":
        checkpoint_path = os.path.join(exp_dir, "checkpoints", "best.pth")

    # dataset
    eval_tf = build_eval_transforms(cfg)
    dataset = GOT10KTrackingDataset(
        cfg=cfg,
        split=args.split,
        transform=eval_tf,
        normalize=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=cfg.train.pin_memory,
        drop_last=False,
    )

    # model / loss
    model = build_smtrack_sair_from_config(cfg).to(device)
    criterion = build_tracking_loss_from_config(cfg).to(device)

    loaded_epoch, _ = load_checkpoint(model, checkpoint_path, device)
    print(f"[Checkpoint] loaded: {checkpoint_path}")
    if loaded_epoch is not None:
        print(f"[Checkpoint] epoch: {loaded_epoch}")

    start = time.time()
    stats = evaluate(
        model=model,
        criterion=criterion,
        loader=loader,
        device=device,
        cfg=cfg,
        split=args.split,
        vis_dir=vis_dir if args.save_vis else os.path.join(eval_dir, "_unused"),
        max_vis_batches=args.max_vis_batches,
    )
    elapsed = time.time() - start

    print("\n" + "=" * 110)
    print(f"[{args.split.upper()}] DONE")
    print("=" * 110)
    print(f"Loss  : {stats['loss']:.4f}")
    print(f"Cls   : {stats['cls']:.4f}")
    print(f"L1    : {stats['l1']:.4f}")
    print(f"GIoU  : {stats['giou']:.4f}")
    print(f"IoU   : {stats['iou']:.4f}")
    print(f"Score : {stats['score']:.4f}")
    print(f"Time  : {format_time(elapsed)}")

    result = {
        "split": args.split,
        "checkpoint": checkpoint_path,
        "loaded_epoch": loaded_epoch,
        "loss": stats["loss"],
        "cls": stats["cls"],
        "l1": stats["l1"],
        "giou": stats["giou"],
        "iou": stats["iou"],
        "score": stats["score"],
        "elapsed_sec": elapsed,
        "num_batches": stats["num_batches"],
    }

    result_path = os.path.join(eval_dir, f"{args.split}_metrics.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"[Saved] {result_path}")
    if args.save_vis:
        print(f"[Saved] visualizations -> {vis_dir}")


if __name__ == "__main__":
    main()