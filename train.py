#train.py
import os
import sys
import time
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from datasets.tracking_dataset import build_got10k_smtrack_dataset
from models.smtrack import SMTrack, MODEL_CONFIGS
from losses.focal import GaussianFocalLoss
from losses.iou import GIoULoss
from utils.bbox import gaussian_label_map, make_regression_targets, decode_box_from_map


def gather_center_predictions(off_map, size_map, centers):
    """
    off_map:  [B, 2, H, W]
    size_map: [B, 2, H, W]
    centers:  [B, 2] -> (y, x)
    """
    B = off_map.shape[0]
    off_pred = []
    size_pred = []
    for b in range(B):
        y, x = centers[b]
        y = int(y.item())
        x = int(x.item())
        off_pred.append(off_map[b, :, y, x])
        size_pred.append(size_map[b, :, y, x])
    return torch.stack(off_pred, 0), torch.stack(size_pred, 0)


def build_targets(cls_map, gt_box, device):
    """
    cls_map: [B,1,H,W]
    gt_box:  [B,4] normalized xyxy
    """
    _, _, Hf, Wf = cls_map.shape

    cls_target = gaussian_label_map(gt_box, Hf, Wf).to(device)
    off_target, size_target, centers = make_regression_targets(gt_box, Hf, Wf)

    off_target = off_target.to(device)
    size_target = size_target.to(device)
    centers = centers.to(device)

    return cls_target, off_target, size_target, centers


def compute_losses(
    cls_map,
    off_map,
    size_map,
    gt_box,
    focal_loss_fn,
    giou_loss_fn,
):
    device = cls_map.device

    cls_target, off_target, size_target, centers = build_targets(cls_map, gt_box, device)

    off_pred_center, size_pred_center = gather_center_predictions(off_map, size_map, centers)
    off_tgt_center, size_tgt_center = gather_center_predictions(off_target, size_target, centers)

    pred_box = decode_box_from_map(cls_map, off_map, size_map)

    loss_cls = focal_loss_fn(cls_map, cls_target)
    loss_l1 = F.l1_loss(off_pred_center, off_tgt_center) + F.l1_loss(size_pred_center, size_tgt_center)
    loss_giou = giou_loss_fn(pred_box, gt_box)
    loss = loss_cls + 2.0 * loss_l1 + 5.0 * loss_giou

    loss_dict = {
        "loss_total": loss,
        "loss_cls": loss_cls.detach(),
        "loss_l1": loss_l1.detach(),
        "loss_giou": loss_giou.detach(),
        "pred_box": pred_box.detach(),
    }
    return loss, loss_dict


def plot_history(history, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = history["epoch"]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_loss_total"], label="train_total")
    plt.plot(epochs, history["val_loss_total"], label="val_total")
    plt.plot(epochs, history["train_loss_cls"], label="train_cls", linestyle="--")
    plt.plot(epochs, history["val_loss_cls"], label="val_cls", linestyle="--")
    plt.plot(epochs, history["train_loss_l1"], label="train_l1", linestyle=":")
    plt.plot(epochs, history["val_loss_l1"], label="val_l1", linestyle=":")
    plt.plot(epochs, history["train_loss_giou"], label="train_giou", linestyle="-.")
    plt.plot(epochs, history["val_loss_giou"], label="val_giou", linestyle="-.")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("SMTrack Training Curves")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_history_json(history, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def train_one_epoch(
    model,
    loader,
    optimizer,
    focal_loss_fn,
    giou_loss_fn,
    device,
    epoch,
):
    model.train()

    running_total = 0.0
    running_cls = 0.0
    running_l1 = 0.0
    running_giou = 0.0

    running_reliability = 0.0
    running_inconsistency = 0.0
    running_corr = 0.0

    start_time = time.time()

    pbar = tqdm(
        loader,
        total=len(loader),
        desc=f"Train {epoch:03d}",
        dynamic_ncols=True,
        leave=True,
    )

    for step, batch in enumerate(pbar, start=1):
        templates = batch["templates"].to(device, non_blocking=True)
        search = batch["search"].to(device, non_blocking=True)
        gt_box = batch["search_box"].to(device, non_blocking=True)

        out = model.forward_train(templates, search)
        cls_map = out["cls_map"]
        off_map = out["off_map"]
        size_map = out["size_map"]
        state_metrics = out.get("state_metrics", {})

        loss, loss_dict = compute_losses(
            cls_map=cls_map,
            off_map=off_map,
            size_map=size_map,
            gt_box=gt_box,
            focal_loss_fn=focal_loss_fn,
            giou_loss_fn=giou_loss_fn,
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_total += float(loss_dict["loss_total"].item())
        running_cls += float(loss_dict["loss_cls"].item())
        running_l1 += float(loss_dict["loss_l1"].item())
        running_giou += float(loss_dict["loss_giou"].item())

        if len(state_metrics) > 0:
            running_reliability += float(state_metrics["reliability_mean"].item())
            running_inconsistency += float(state_metrics["inconsistency_mean"].item())
            running_corr += float(state_metrics["delta_corr_norm_mean"].item())

        avg_total = running_total / step
        avg_cls = running_cls / step
        avg_l1 = running_l1 / step
        avg_giou = running_giou / step
        avg_rel = running_reliability / step
        avg_inc = running_inconsistency / step
        avg_corr = running_corr / step

        pbar.set_postfix(
            loss=f"{avg_total:.4f}",
            cls=f"{avg_cls:.4f}",
            l1=f"{avg_l1:.4f}",
            giou=f"{avg_giou:.4f}",
            rel=f"{avg_rel:.3f}",
            inc=f"{avg_inc:.3f}",
            corr=f"{avg_corr:.3f}",
            lr_b=f"{optimizer.param_groups[0]['lr']:.2e}",
            lr_h=f"{optimizer.param_groups[1]['lr']:.2e}",
        )

    epoch_time = time.time() - start_time

    metrics = {
        "loss_total": running_total / len(loader),
        "loss_cls": running_cls / len(loader),
        "loss_l1": running_l1 / len(loader),
        "loss_giou": running_giou / len(loader),
        "reliability_mean": running_reliability / len(loader),
        "inconsistency_mean": running_inconsistency / len(loader),
        "delta_corr_norm_mean": running_corr / len(loader),
        "time_sec": epoch_time,
    }
    return metrics


@torch.no_grad()
def validate_one_epoch(
    model,
    loader,
    focal_loss_fn,
    giou_loss_fn,
    device,
    epoch,
):
    model.eval()

    running_total = 0.0
    running_cls = 0.0
    running_l1 = 0.0
    running_giou = 0.0

    running_reliability = 0.0
    running_inconsistency = 0.0
    running_corr = 0.0

    start_time = time.time()

    pbar = tqdm(
        loader,
        total=len(loader),
        desc=f"Val   {epoch:03d}",
        dynamic_ncols=True,
        leave=True,
    )

    for step, batch in enumerate(pbar, start=1):
        templates = batch["templates"].to(device, non_blocking=True)
        search = batch["search"].to(device, non_blocking=True)
        gt_box = batch["search_box"].to(device, non_blocking=True)

        out = model.forward_train(templates, search)
        cls_map = out["cls_map"]
        off_map = out["off_map"]
        size_map = out["size_map"]
        state_metrics = out.get("state_metrics", {})

        _, loss_dict = compute_losses(
            cls_map=cls_map,
            off_map=off_map,
            size_map=size_map,
            gt_box=gt_box,
            focal_loss_fn=focal_loss_fn,
            giou_loss_fn=giou_loss_fn,
        )

        running_total += float(loss_dict["loss_total"].item())
        running_cls += float(loss_dict["loss_cls"].item())
        running_l1 += float(loss_dict["loss_l1"].item())
        running_giou += float(loss_dict["loss_giou"].item())

        if len(state_metrics) > 0:
            running_reliability += float(state_metrics["reliability_mean"].item())
            running_inconsistency += float(state_metrics["inconsistency_mean"].item())
            running_corr += float(state_metrics["delta_corr_norm_mean"].item())

        avg_total = running_total / step
        avg_cls = running_cls / step
        avg_l1 = running_l1 / step
        avg_giou = running_giou / step
        avg_rel = running_reliability / step
        avg_inc = running_inconsistency / step
        avg_corr = running_corr / step

        pbar.set_postfix(
            loss=f"{avg_total:.4f}",
            cls=f"{avg_cls:.4f}",
            l1=f"{avg_l1:.4f}",
            giou=f"{avg_giou:.4f}",
            rel=f"{avg_rel:.3f}",
            inc=f"{avg_inc:.3f}",
            corr=f"{avg_corr:.3f}",
        )

    epoch_time = time.time() - start_time

    metrics = {
        "loss_total": running_total / len(loader),
        "loss_cls": running_cls / len(loader),
        "loss_l1": running_l1 / len(loader),
        "loss_giou": running_giou / len(loader),
        "reliability_mean": running_reliability / len(loader),
        "inconsistency_mean": running_inconsistency / len(loader),
        "delta_corr_norm_mean": running_corr / len(loader),
        "time_sec": epoch_time,
    }
    return metrics


def save_checkpoint(
    save_path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_val_loss,
    variant,
    history,
):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_val_loss": best_val_loss,
        "variant": variant,
        "history": history,
    }
    torch.save(ckpt, save_path)
    print(f"[checkpoint] saved: {save_path}")


def main():
    # -----------------------------
    # config
    # -----------------------------
    variant = "SMTrack-S256"
    cfg = MODEL_CONFIGS[variant]

    root_dir = r"E:\SMTrack\data\GOT10K"
    save_dir = Path(r"E:\SMTrack\checkpoints")
    save_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    num_epochs = 10
    batch_size = 2
    num_workers = 0
    train_samples_per_epoch = 100
    val_samples_per_epoch = 20

    # -----------------------------
    # dataset / loader
    # -----------------------------
    train_ds = build_got10k_smtrack_dataset(
        variant=variant,
        root_dir=root_dir,
        split="train",
        samples_per_epoch=train_samples_per_epoch,
        train=True,
    )

    val_ds = build_got10k_smtrack_dataset(
        variant=variant,
        root_dir=root_dir,
        split="val",
        samples_per_epoch=val_samples_per_epoch,
        train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    # -----------------------------
    # model / loss / optimizer
    # -----------------------------
    model = SMTrack(variant=variant, num_templates=4).to(device)

    focal_loss_fn = GaussianFocalLoss()
    giou_loss_fn = GIoULoss()

    optimizer = torch.optim.AdamW(
        [
            {
                "params": list(model.patch_embed.parameters()) + list(model.blocks.parameters()),
                "lr": 4e-5,
            },
            {
                "params": model.box_head.parameters(),
                "lr": 4e-4,
            },
        ],
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=0.0,
    )

    # -----------------------------
    # start print
    # -----------------------------
    print("=" * 80)
    print("[train.py] start training")
    print(f"[train.py] device: {device}")
    print(f"[train.py] variant: {variant}")
    print(f"[train.py] template_size: {cfg['template_size']}")
    print(f"[train.py] search_size: {cfg['search_size']}")
    print(f"[train.py] depth: {cfg['depth']}")
    print(f"[train.py] dim: {cfg['dim']}")
    print(f"[train.py] n_state: {cfg['n_state']}")
    print(f"[train.py] train_samples_per_epoch: {train_samples_per_epoch}")
    print(f"[train.py] val_samples_per_epoch: {val_samples_per_epoch}")
    print(f"[train.py] batch_size: {batch_size}")
    print(f"[train.py] num_epochs: {num_epochs}")
    print("=" * 80)

    batch = next(iter(train_loader))
    print("[train.py] sanity batch templates:", batch["templates"].shape)
    print("[train.py] sanity batch search:", batch["search"].shape)
    print("[train.py] sanity batch search_box:", batch["search_box"].shape)

    # -----------------------------
    # history
    # -----------------------------
    history = {
        "epoch": [],
        "train_loss_total": [],
        "train_loss_cls": [],
        "train_loss_l1": [],
        "train_loss_giou": [],
        "train_reliability_mean": [],
        "train_inconsistency_mean": [],
        "train_delta_corr_norm_mean": [],
        "val_loss_total": [],
        "val_loss_cls": [],
        "val_loss_l1": [],
        "val_loss_giou": [],
        "val_reliability_mean": [],
        "val_inconsistency_mean": [],
        "val_delta_corr_norm_mean": [],
        "lr_backbone": [],
        "lr_head": [],
    }

    best_val_loss = float("inf")

    # -----------------------------
    # training loop
    # -----------------------------
    for epoch in range(1, num_epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            focal_loss_fn=focal_loss_fn,
            giou_loss_fn=giou_loss_fn,
            device=device,
            epoch=epoch,
        )

        val_metrics = validate_one_epoch(
            model=model,
            loader=val_loader,
            focal_loss_fn=focal_loss_fn,
            giou_loss_fn=giou_loss_fn,
            device=device,
            epoch=epoch,
        )

        scheduler.step()

        lr_backbone = optimizer.param_groups[0]["lr"]
        lr_head = optimizer.param_groups[1]["lr"]

        history["epoch"].append(epoch)
        history["train_loss_total"].append(train_metrics["loss_total"])
        history["train_loss_cls"].append(train_metrics["loss_cls"])
        history["train_loss_l1"].append(train_metrics["loss_l1"])
        history["train_loss_giou"].append(train_metrics["loss_giou"])
        history["train_reliability_mean"].append(train_metrics["reliability_mean"])
        history["train_inconsistency_mean"].append(train_metrics["inconsistency_mean"])
        history["train_delta_corr_norm_mean"].append(train_metrics["delta_corr_norm_mean"])

        history["val_loss_total"].append(val_metrics["loss_total"])
        history["val_loss_cls"].append(val_metrics["loss_cls"])
        history["val_loss_l1"].append(val_metrics["loss_l1"])
        history["val_loss_giou"].append(val_metrics["loss_giou"])
        history["val_reliability_mean"].append(val_metrics["reliability_mean"])
        history["val_inconsistency_mean"].append(val_metrics["inconsistency_mean"])
        history["val_delta_corr_norm_mean"].append(val_metrics["delta_corr_norm_mean"])

        history["lr_backbone"].append(lr_backbone)
        history["lr_head"].append(lr_head)

        print(
            f"[epoch summary] epoch={epoch:03d} "
            f"train_loss={train_metrics['loss_total']:.4f} "
            f"val_loss={val_metrics['loss_total']:.4f} "
            f"train_rel={train_metrics['reliability_mean']:.3f} "
            f"train_inc={train_metrics['inconsistency_mean']:.3f} "
            f"train_corr={train_metrics['delta_corr_norm_mean']:.3f} "
            f"val_rel={val_metrics['reliability_mean']:.3f} "
            f"val_inc={val_metrics['inconsistency_mean']:.3f} "
            f"val_corr={val_metrics['delta_corr_norm_mean']:.3f} "
            f"lr_backbone={lr_backbone:.8f} "
            f"lr_head={lr_head:.8f} "
            f"time_train={train_metrics['time_sec']:.1f}s "
            f"time_val={val_metrics['time_sec']:.1f}s"
        )

        plot_history(history, save_dir / "loss_curve.png")
        save_history_json(history, save_dir / "history.json")

        save_checkpoint(
            save_path=save_dir / "latest.pth",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_loss=best_val_loss,
            variant=variant,
            history=history,
        )

        save_checkpoint(
            save_path=save_dir / f"epoch_{epoch:03d}.pth",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_loss=best_val_loss,
            variant=variant,
            history=history,
        )

        if val_metrics["loss_total"] < best_val_loss:
            best_val_loss = val_metrics["loss_total"]
            save_checkpoint(
                save_path=save_dir / "best.pth",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_loss=best_val_loss,
                variant=variant,
                history=history,
            )
            print(f"[train.py] new best val loss: {best_val_loss:.4f}")

    print("=" * 80)
    print("[train.py] training finished")
    print(f"[train.py] best val loss: {best_val_loss:.4f}")
    print(f"[train.py] curve saved to: {save_dir / 'loss_curve.png'}")
    print(f"[train.py] history saved to: {save_dir / 'history.json'}")
    print("=" * 80)


if __name__ == "__main__":
    main()