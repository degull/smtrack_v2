# tools/train.py

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from configs.default import get_config
from datasets.transforms import build_eval_transforms, build_train_transforms
from datasets.tracking_dataset import GOT10KTrackingDataset
from losses.tracking_loss import build_tracking_loss_from_config
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.bbox_ops import box_cxcywh_to_xyxy, matched_box_iou
from utils.misc import (
    AverageMeter,
    compute_eta,
    ensure_dir,
    format_time,
    get_device,
    set_seed,
    to_device,
)


# =========================================================
# Visualization / logging utils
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


def save_training_curves(history: Dict[str, List[float]], save_dir: str) -> None:
    ensure_dir(save_dir)

    if len(history["train_loss"]) == 0:
        return

    epochs = list(range(1, len(history["train_loss"]) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training / Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curve.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_iou"], label="train_iou")
    plt.plot(epochs, history["val_iou"], label="val_iou")
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.title("Training / Validation IoU")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "iou_curve.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_score"], label="train_score")
    plt.plot(epochs, history["val_score"], label="val_score")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Training / Validation Score")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "score_curve.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_state_norm"], label="train_state_norm")
    plt.plot(epochs, history["val_state_norm"], label="val_state_norm")
    plt.xlabel("Epoch")
    plt.ylabel("State Norm")
    plt.title("Training / Validation State Norm")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "state_norm_curve.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["lr"], label="lr")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate Schedule")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "lr_curve.png"))
    plt.close()


def save_history_json(history: Dict[str, List[float]], save_path: str) -> None:
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def load_history_json(history_path: str) -> Optional[Dict[str, List[float]]]:
    if not os.path.isfile(history_path):
        return None
    with open(history_path, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================================================
# Metric utils
# =========================================================
def compute_batch_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
    target_xyxy = box_cxcywh_to_xyxy(target_boxes)
    iou = matched_box_iou(pred_xyxy, target_xyxy)
    return iou.clamp(0.0, 1.0)


def build_quality_targets(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        iou = compute_batch_iou(pred_boxes.detach(), target_boxes.detach())
        if valid_mask.ndim == 2:
            valid = valid_mask.float().view(-1)
        else:
            valid = valid_mask.float()
        quality = (iou * valid).unsqueeze(-1)
    return quality


# =========================================================
# Config getters
# =========================================================
def get_num_workers(cfg) -> int:
    return int(getattr(cfg.train, "num_workers", 4))


def get_temporal_unroll(cfg) -> int:
    return int(getattr(cfg.train, "temporal_unroll", 3))


def get_state_detach_interval(cfg) -> int:
    return int(getattr(cfg.train, "state_detach_interval", 3))


def get_use_template_update_training(cfg) -> bool:
    return bool(getattr(cfg.train, "use_template_update_training", True))


def get_train_template_update_interval(cfg) -> int:
    return int(getattr(cfg.train, "train_template_update_interval", 1))


def get_teacher_force_template(cfg) -> bool:
    return bool(getattr(cfg.train, "teacher_force_template", True))


def get_teacher_force_prob(cfg) -> float:
    return float(getattr(cfg.train, "teacher_force_prob", 1.0))


def get_keep_initial_template(cfg) -> bool:
    return bool(getattr(cfg.train, "keep_initial_template", True))


def get_num_templates(cfg) -> int:
    return int(getattr(cfg.data, "num_templates", 1))


# -------- state stability config --------
def get_use_state_stability(cfg) -> bool:
    return bool(getattr(cfg.train, "use_state_stability", True))


def get_state_clip_value(cfg) -> float:
    return float(getattr(cfg.train, "state_clip_value", 10.0))


def get_state_norm_clip_value(cfg) -> float:
    return float(getattr(cfg.train, "state_norm_clip_value", 200.0))


def get_state_reset_threshold(cfg) -> float:
    return float(getattr(cfg.train, "state_reset_threshold", 1000.0))


def get_skip_nonfinite_outputs(cfg) -> bool:
    return bool(getattr(cfg.train, "skip_nonfinite_outputs", True))


def get_state_stability_eps(cfg) -> float:
    return float(getattr(cfg.train, "state_stability_eps", 1e-6))


def build_temporal_weights(seq_len: int, cfg, device: torch.device) -> torch.Tensor:
    mode = str(getattr(cfg.train, "temporal_loss_type", "weighted")).lower()
    raw = tuple(getattr(cfg.train, "temporal_loss_weights", (0.2, 0.3, 0.5)))

    if mode == "mean":
        w = torch.ones(seq_len, device=device, dtype=torch.float32)
        return w / w.sum().clamp_min(1e-6)

    if len(raw) == seq_len:
        w = torch.tensor(raw, device=device, dtype=torch.float32)
        return w / w.sum().clamp_min(1e-6)

    w = torch.arange(1, seq_len + 1, device=device, dtype=torch.float32)
    return w / w.sum().clamp_min(1e-6)


# =========================================================
# State handling
# =========================================================
def detach_state_list(h_prev_list):
    if h_prev_list is None:
        return None
    if isinstance(h_prev_list, (list, tuple)):
        detached = []
        for x in h_prev_list:
            if torch.is_tensor(x):
                detached.append(x.detach())
            else:
                detached.append(x)
        return detached
    if torch.is_tensor(h_prev_list):
        return h_prev_list.detach()
    return h_prev_list


def extract_state_list_from_outputs(outputs: Dict[str, torch.Tensor]):
    possible_keys = [
        "h_prev_list",
        "h_next_list",
        "state_list",
        "states",
        "hidden_states",
        "memory",
        "memories",
    ]
    for k in possible_keys:
        if k in outputs:
            return outputs[k]
    return None


def compute_state_norm(h_prev_list) -> float:
    if h_prev_list is None:
        return 0.0
    vals = []
    if isinstance(h_prev_list, (list, tuple)):
        for x in h_prev_list:
            if torch.is_tensor(x):
                vals.append(x.detach().float().norm().item())
    elif torch.is_tensor(h_prev_list):
        vals.append(h_prev_list.detach().float().norm().item())
    return float(sum(vals) / max(len(vals), 1)) if len(vals) > 0 else 0.0


def is_state_list_finite(h_prev_list) -> bool:
    if h_prev_list is None:
        return True
    if isinstance(h_prev_list, (list, tuple)):
        for x in h_prev_list:
            if torch.is_tensor(x) and not torch.isfinite(x).all():
                return False
        return True
    if torch.is_tensor(h_prev_list):
        return bool(torch.isfinite(h_prev_list).all())
    return True


def stabilize_state_tensor(
    x: torch.Tensor,
    clip_value: float,
    norm_clip_value: float,
    eps: float,
) -> torch.Tensor:
    x = torch.clamp(x, min=-clip_value, max=clip_value)

    flat = x.flatten(start_dim=1)
    norms = torch.norm(flat, dim=1, keepdim=True).clamp_min(eps)
    scale = torch.clamp(norm_clip_value / norms, max=1.0)
    flat = flat * scale
    x = flat.view_as(x)
    return x


def stabilize_state_list(h_prev_list, cfg):
    if h_prev_list is None:
        return None

    if not get_use_state_stability(cfg):
        return h_prev_list

    clip_value = get_state_clip_value(cfg)
    norm_clip_value = get_state_norm_clip_value(cfg)
    eps = get_state_stability_eps(cfg)

    if isinstance(h_prev_list, (list, tuple)):
        out = []
        for x in h_prev_list:
            if torch.is_tensor(x):
                if not torch.isfinite(x).all():
                    return None
                out.append(stabilize_state_tensor(x, clip_value, norm_clip_value, eps))
            else:
                out.append(x)
        return out

    if torch.is_tensor(h_prev_list):
        if not torch.isfinite(h_prev_list).all():
            return None
        return stabilize_state_tensor(h_prev_list, clip_value, norm_clip_value, eps)

    return h_prev_list


def maybe_reset_state_list(h_prev_list, cfg):
    if h_prev_list is None:
        return None

    if not is_state_list_finite(h_prev_list):
        return None

    state_norm = compute_state_norm(h_prev_list)
    if state_norm > get_state_reset_threshold(cfg):
        return None
    return h_prev_list


# =========================================================
# Batch parsing
# =========================================================
def temporal_batch_from_pair_batch(batch: Dict[str, torch.Tensor]):
    template = batch["template"]
    search = batch["search"]
    target_boxes = batch["search_bbox"].float()
    valid_mask = batch["valid"].float()

    search_seq = search.unsqueeze(1)
    target_seq = target_boxes.unsqueeze(1)
    valid_seq = valid_mask.unsqueeze(1)

    if "search_template_seq" in batch:
        search_template_seq = batch["search_template_seq"][:, :1]
    else:
        search_template_seq = None

    return template, search_seq, target_seq, valid_seq, search_template_seq


def parse_temporal_batch(batch: Dict[str, torch.Tensor], cfg):
    if "search_seq" in batch and "search_bbox_seq" in batch:
        template = batch["template"]
        search_seq = batch["search_seq"]
        target_seq = batch["search_bbox_seq"].float()

        if "valid_seq" in batch:
            valid_seq = batch["valid_seq"].float()
        else:
            valid_seq = torch.ones(
                target_seq.shape[0],
                target_seq.shape[1],
                1,
                dtype=target_seq.dtype,
                device=target_seq.device,
            )

        search_template_seq = batch.get("search_template_seq", None)
        return template, search_seq, target_seq, valid_seq, search_template_seq

    return temporal_batch_from_pair_batch(batch)


# =========================================================
# Template memory
# =========================================================
def template_tensor_to_memory_list(template: torch.Tensor) -> List[torch.Tensor]:
    if template.dim() == 4:
        return [template]
    if template.dim() == 5:
        return [template[:, i] for i in range(template.shape[1])]
    raise ValueError(f"template must be 4D or 5D, got {list(template.shape)}")


def template_memory_to_input(template_memory: List[torch.Tensor]) -> torch.Tensor:
    if len(template_memory) == 1:
        return template_memory[0]
    return torch.stack(template_memory, dim=1)


def update_template_memory(
    template_memory: List[torch.Tensor],
    new_template: torch.Tensor,
    max_templates: int,
    keep_initial_template: bool,
) -> List[torch.Tensor]:
    if max_templates <= 1:
        return [new_template]

    if keep_initial_template and len(template_memory) > 0:
        initial_template = template_memory[0]
        dynamic_templates = template_memory[1:] + [new_template]
        dynamic_templates = dynamic_templates[-(max_templates - 1):]
        return [initial_template] + dynamic_templates

    updated = template_memory + [new_template]
    return updated[-max_templates:]


# =========================================================
# Temporal forward
# =========================================================
def run_temporal_forward(
    model,
    criterion,
    template: torch.Tensor,
    search_seq: torch.Tensor,
    target_seq: torch.Tensor,
    valid_seq: torch.Tensor,
    search_template_seq: Optional[torch.Tensor],
    cfg,
    is_train: bool,
):
    _, T, _, _, _ = search_seq.shape
    h_prev_list = None

    max_templates = get_num_templates(cfg)
    template_memory = template_tensor_to_memory_list(template)

    seq_weights = build_temporal_weights(T, cfg, device=search_seq.device)

    step_losses = []
    step_cls = []
    step_l1 = []
    step_giou = []
    step_ious = []
    step_scores = []
    step_score_targets = []

    final_outputs = None
    final_target_boxes = None

    state_detach_interval = max(1, get_state_detach_interval(cfg))
    use_template_update_training = get_use_template_update_training(cfg)
    train_template_update_interval = max(1, get_train_template_update_interval(cfg))
    teacher_force_template = get_teacher_force_template(cfg)
    teacher_force_prob = get_teacher_force_prob(cfg)
    keep_initial_template = get_keep_initial_template(cfg)

    for t in range(T):
        h_prev_list = maybe_reset_state_list(h_prev_list, cfg)
        h_prev_list = stabilize_state_list(h_prev_list, cfg)

        search_t = search_seq[:, t]
        target_boxes_t = target_seq[:, t]
        valid_mask_t = valid_seq[:, t]

        template_input_t = template_memory_to_input(template_memory)

        outputs = model(
            template=template_input_t,
            search=search_t,
            h_prev_list=h_prev_list,
            return_aux=False,
        )

        pred_boxes_t = outputs["pred_boxes"]
        pred_scores_t = outputs["pred_scores"]

        if get_skip_nonfinite_outputs(cfg):
            if (not torch.isfinite(pred_boxes_t).all()) or (not torch.isfinite(pred_scores_t).all()):
                return None, None, None, None, {
                    "skip_batch": True,
                    "skip_reason": "nonfinite_model_outputs",
                }

        target_scores_t = build_quality_targets(
            pred_boxes=pred_boxes_t,
            target_boxes=target_boxes_t,
            valid_mask=valid_mask_t,
        )

        loss_t, loss_dict_t = criterion(
            pred_boxes=pred_boxes_t,
            pred_scores=pred_scores_t,
            target_boxes=target_boxes_t,
            target_scores=target_scores_t,
            return_aux=True,
        )

        if not torch.isfinite(loss_t):
            return None, None, None, None, {
                "skip_batch": True,
                "skip_reason": "nonfinite_loss",
            }

        step_losses.append(loss_t)
        step_cls.append(loss_dict_t["loss_cls"])
        step_l1.append(loss_dict_t["loss_l1"])
        step_giou.append(loss_dict_t["loss_giou"])

        with torch.no_grad():
            step_ious.append(compute_batch_iou(pred_boxes_t.detach(), target_boxes_t.detach()).mean())
            step_scores.append(pred_scores_t.detach().sigmoid().mean())
            step_score_targets.append(target_scores_t.detach().mean())

        next_state = extract_state_list_from_outputs(outputs)
        next_state = stabilize_state_list(next_state, cfg)
        next_state = maybe_reset_state_list(next_state, cfg)
        h_prev_list = next_state

        if h_prev_list is not None and ((t + 1) % state_detach_interval == 0):
            h_prev_list = detach_state_list(h_prev_list)

        if (
            is_train
            and use_template_update_training
            and search_template_seq is not None
            and ((t + 1) % train_template_update_interval == 0)
        ):
            use_gt_template_update = (
                teacher_force_template
                and (torch.rand(1, device=search_seq.device).item() < teacher_force_prob)
            )

            if use_gt_template_update:
                new_template = search_template_seq[:, t]
                template_memory = update_template_memory(
                    template_memory=template_memory,
                    new_template=new_template,
                    max_templates=max_templates,
                    keep_initial_template=keep_initial_template,
                )

        final_outputs = outputs
        final_target_boxes = target_boxes_t

    weighted_loss = torch.stack(step_losses) * seq_weights
    total_loss = weighted_loss.sum()

    agg_loss_dict = {
        "loss_cls": (torch.stack(step_cls) * seq_weights).sum(),
        "loss_l1": (torch.stack(step_l1) * seq_weights).sum(),
        "loss_giou": (torch.stack(step_giou) * seq_weights).sum(),
    }

    stats = {
        "iou": float((torch.stack(step_ious) * seq_weights).sum().item()),
        "score": float((torch.stack(step_scores) * seq_weights).sum().item()),
        "score_tgt": float((torch.stack(step_score_targets) * seq_weights).sum().item()),
        "seq_len": T,
        "state_norm": compute_state_norm(h_prev_list),
        "skip_batch": False,
    }

    return total_loss, agg_loss_dict, final_outputs, final_target_boxes, stats


# =========================================================
# Scheduler / checkpoint
# =========================================================
class WarmupCosineScheduler:
    def __init__(self, optimizer, base_lr, min_lr, total_epochs, warmup_epochs=5):
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(max(0, warmup_epochs))
        self.last_epoch = 0

    def step(self):
        self.last_epoch += 1
        lr = self.get_lr(self.last_epoch)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_lr(self, epoch: int) -> float:
        if self.warmup_epochs > 0 and epoch <= self.warmup_epochs:
            alpha = epoch / float(self.warmup_epochs)
            return self.base_lr * alpha

        if self.total_epochs <= self.warmup_epochs:
            return self.min_lr

        progress = (epoch - self.warmup_epochs) / float(self.total_epochs - self.warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def state_dict(self):
        return {
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "total_epochs": self.total_epochs,
            "warmup_epochs": self.warmup_epochs,
            "last_epoch": self.last_epoch,
        }

    def load_state_dict(self, state_dict):
        self.base_lr = state_dict["base_lr"]
        self.min_lr = state_dict["min_lr"]
        self.total_epochs = state_dict["total_epochs"]
        self.warmup_epochs = state_dict["warmup_epochs"]
        self.last_epoch = state_dict["last_epoch"]
        lr = self.get_lr(self.last_epoch)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    history: Dict[str, List[float]],
    save_path: str,
) -> None:
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "history": history,
    }
    torch.save(state, save_path)


def build_empty_history() -> Dict[str, List[float]]:
    return {
        "train_loss": [],
        "train_cls": [],
        "train_l1": [],
        "train_giou": [],
        "train_iou": [],
        "train_score": [],
        "train_seq_len": [],
        "train_state_norm": [],
        "val_loss": [],
        "val_cls": [],
        "val_l1": [],
        "val_giou": [],
        "val_iou": [],
        "val_score": [],
        "val_seq_len": [],
        "val_state_norm": [],
        "lr": [],
    }


def infer_best_val_iou_from_history(history: Dict[str, List[float]]) -> float:
    val_iou_list = history.get("val_iou", [])
    if len(val_iou_list) == 0:
        return -1.0
    return float(max(val_iou_list))


def try_resume_training(
    model,
    optimizer,
    scheduler,
    scaler,
    exp_dir: str,
    ckpt_dir: str,
    device: torch.device,
):
    latest_path = os.path.join(ckpt_dir, "latest.pth")
    history_path = os.path.join(exp_dir, "history.json")

    start_epoch = 1
    history = build_empty_history()
    best_val_iou = -1.0
    resumed = False
    resume_path = None

    if os.path.isfile(history_path):
        loaded_history = load_history_json(history_path)
        if loaded_history is not None:
            history = loaded_history
            best_val_iou = infer_best_val_iou_from_history(history)

    if os.path.isfile(latest_path):
        resume_path = latest_path
    else:
        return start_epoch, history, best_val_iou, resumed, resume_path

    print(f"[Resume] Loading checkpoint: {resume_path}")
    checkpoint = torch.load(resume_path, map_location=device)

    model.load_state_dict(checkpoint["model"], strict=True)

    if "optimizer" in checkpoint and checkpoint["optimizer"] is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if "scheduler" in checkpoint and checkpoint["scheduler"] is not None and scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])

    if "scaler" in checkpoint and checkpoint["scaler"] is not None and scaler is not None:
        scaler.load_state_dict(checkpoint["scaler"])

    if "history" in checkpoint and checkpoint["history"] is not None:
        history = checkpoint["history"]
        best_val_iou = infer_best_val_iou_from_history(history)

    last_epoch = int(checkpoint.get("epoch", 0))
    start_epoch = last_epoch + 1
    resumed = True

    print(f"[Resume] Last finished epoch: {last_epoch}")
    print(f"[Resume] Next epoch: {start_epoch}")
    print(f"[Resume] Best val IoU so far: {best_val_iou:.4f}")

    return start_epoch, history, best_val_iou, resumed, resume_path


# =========================================================
# Train / val epoch
# =========================================================
def train_one_epoch(
    model,
    criterion,
    optimizer,
    scaler,
    loader,
    device,
    cfg,
    epoch: int,
    total_epochs: int,
    epoch_start_time: float,
    preview_dir: str,
):
    model.train()

    loss_meter = AverageMeter("loss")
    cls_meter = AverageMeter("cls")
    l1_meter = AverageMeter("l1")
    giou_meter = AverageMeter("giou")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_target_meter = AverageMeter("score_tgt")
    seq_len_meter = AverageMeter("seq_len")
    state_norm_meter = AverageMeter("state_norm")

    num_batches = len(loader)
    skipped_batches = 0

    for batch_idx, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)

        template, search_seq, target_seq, valid_seq, search_template_seq = parse_temporal_batch(batch, cfg)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(cfg.train.amp and device.type == "cuda")):
            loss, loss_dict, final_outputs, final_target_boxes, stats = run_temporal_forward(
                model=model,
                criterion=criterion,
                template=template,
                search_seq=search_seq,
                target_seq=target_seq,
                valid_seq=valid_seq,
                search_template_seq=search_template_seq,
                cfg=cfg,
                is_train=True,
            )

        if stats is not None and stats.get("skip_batch", False):
            skipped_batches += 1
            print(
                f"[Warning] Skip batch at epoch={epoch}, batch={batch_idx}, "
                f"reason={stats.get('skip_reason', 'unknown')}"
            )
            optimizer.zero_grad(set_to_none=True)
            continue

        if loss is None or (not torch.isfinite(loss)):
            skipped_batches += 1
            print(
                f"[Warning] Non-finite loss detected at epoch={epoch}, batch={batch_idx}. Skipping."
            )
            optimizer.zero_grad(set_to_none=True)
            continue

        if cfg.train.amp and device.type == "cuda":
            scaler.scale(loss).backward()
            if getattr(cfg.train, "clip_grad", None) is not None and cfg.train.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if getattr(cfg.train, "clip_grad", None) is not None and cfg.train.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            optimizer.step()

        pred_boxes = final_outputs["pred_boxes"]
        pred_scores = final_outputs["pred_scores"]

        bs = search_seq.shape[0]
        loss_meter.update(loss.item(), bs)
        cls_meter.update(loss_dict["loss_cls"].item(), bs)
        l1_meter.update(loss_dict["loss_l1"].item(), bs)
        giou_meter.update(loss_dict["loss_giou"].item(), bs)
        iou_meter.update(stats["iou"], bs)
        score_meter.update(stats["score"], bs)
        score_target_meter.update(stats["score_tgt"], bs)
        seq_len_meter.update(stats["seq_len"], bs)
        state_norm_meter.update(stats["state_norm"], bs)

        epoch_eta = compute_eta(epoch_start_time, batch_idx, num_batches)
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"[Train] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"Cls {cls_meter.avg:.4f} | "
            f"L1 {l1_meter.avg:.4f} | "
            f"GIoU {giou_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"Score {score_meter.avg:.4f} | "
            f"ScoreTgt {score_target_meter.avg:.4f} | "
            f"SeqLen {seq_len_meter.avg:.2f} | "
            f"StateNorm {state_norm_meter.avg:.4f} | "
            f"Skipped {skipped_batches} | "
            f"LR {lr_now:.6e} | "
            f"ETA {epoch_eta}"
        )

        if batch_idx == 1:
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"train_epoch_{epoch:03d}.jpg")
            title = (
                f"Train E{epoch:03d} "
                f"IoU={stats['iou']:.3f} PredScore={pred_scores.detach().sigmoid().mean().item():.3f}"
            )
            last_search = search_seq[:, -1]
            draw_boxes_on_search_image(
                search_tensor=last_search[0].detach().cpu(),
                gt_box_norm=final_target_boxes[0].detach().cpu(),
                pred_box_norm=pred_boxes[0].detach().cpu(),
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
            )

    return {
        "loss": loss_meter.avg,
        "cls": cls_meter.avg,
        "l1": l1_meter.avg,
        "giou": giou_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "seq_len": seq_len_meter.avg,
        "state_norm": state_norm_meter.avg,
        "skipped_batches": skipped_batches,
    }


@torch.no_grad()
def validate_one_epoch(
    model,
    criterion,
    loader,
    device,
    cfg,
    epoch: int,
    total_epochs: int,
    preview_dir: str,
):
    model.eval()

    loss_meter = AverageMeter("loss")
    cls_meter = AverageMeter("cls")
    l1_meter = AverageMeter("l1")
    giou_meter = AverageMeter("giou")
    iou_meter = AverageMeter("iou")
    score_meter = AverageMeter("score")
    score_target_meter = AverageMeter("score_tgt")
    seq_len_meter = AverageMeter("seq_len")
    state_norm_meter = AverageMeter("state_norm")

    num_batches = len(loader)
    start_time = time.time()
    skipped_batches = 0

    for batch_idx, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)

        template, search_seq, target_seq, valid_seq, search_template_seq = parse_temporal_batch(batch, cfg)

        loss, loss_dict, final_outputs, final_target_boxes, stats = run_temporal_forward(
            model=model,
            criterion=criterion,
            template=template,
            search_seq=search_seq,
            target_seq=target_seq,
            valid_seq=valid_seq,
            search_template_seq=search_template_seq,
            cfg=cfg,
            is_train=False,
        )

        if stats is not None and stats.get("skip_batch", False):
            skipped_batches += 1
            print(
                f"[Warning] Skip val batch at epoch={epoch}, batch={batch_idx}, "
                f"reason={stats.get('skip_reason', 'unknown')}"
            )
            continue

        if loss is None or (not torch.isfinite(loss)):
            skipped_batches += 1
            print(f"[Warning] Non-finite val loss at epoch={epoch}, batch={batch_idx}. Skipping.")
            continue

        pred_boxes = final_outputs["pred_boxes"]
        pred_scores = final_outputs["pred_scores"]

        bs = search_seq.shape[0]
        loss_meter.update(loss.item(), bs)
        cls_meter.update(loss_dict["loss_cls"].item(), bs)
        l1_meter.update(loss_dict["loss_l1"].item(), bs)
        giou_meter.update(loss_dict["loss_giou"].item(), bs)
        iou_meter.update(stats["iou"], bs)
        score_meter.update(stats["score"], bs)
        score_target_meter.update(stats["score_tgt"], bs)
        seq_len_meter.update(stats["seq_len"], bs)
        state_norm_meter.update(stats["state_norm"], bs)

        eta = compute_eta(start_time, batch_idx, num_batches)

        print(
            f"[Valid] Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Batch {batch_idx:04d}/{num_batches:04d} | "
            f"Loss {loss_meter.avg:.4f} | "
            f"Cls {cls_meter.avg:.4f} | "
            f"L1 {l1_meter.avg:.4f} | "
            f"GIoU {giou_meter.avg:.4f} | "
            f"IoU {iou_meter.avg:.4f} | "
            f"Score {score_meter.avg:.4f} | "
            f"ScoreTgt {score_target_meter.avg:.4f} | "
            f"SeqLen {seq_len_meter.avg:.2f} | "
            f"StateNorm {state_norm_meter.avg:.4f} | "
            f"Skipped {skipped_batches} | "
            f"ETA {eta}"
        )

        if batch_idx == 1:
            ensure_dir(preview_dir)
            save_path = os.path.join(preview_dir, f"val_epoch_{epoch:03d}.jpg")
            title = (
                f"Val E{epoch:03d} "
                f"IoU={stats['iou']:.3f} PredScore={pred_scores.detach().sigmoid().mean().item():.3f}"
            )
            last_search = search_seq[:, -1]
            draw_boxes_on_search_image(
                search_tensor=last_search[0].detach().cpu(),
                gt_box_norm=final_target_boxes[0].detach().cpu(),
                pred_box_norm=pred_boxes[0].detach().cpu(),
                mean=cfg.data.mean,
                std=cfg.data.std,
                save_path=save_path,
                title_text=title,
            )

    return {
        "loss": loss_meter.avg,
        "cls": cls_meter.avg,
        "l1": l1_meter.avg,
        "giou": giou_meter.avg,
        "iou": iou_meter.avg,
        "score": score_meter.avg,
        "seq_len": seq_len_meter.avg,
        "state_norm": state_norm_meter.avg,
        "skipped_batches": skipped_batches,
    }


# =========================================================
# Main
# =========================================================
def main():
    cfg = get_config()
    set_seed(cfg.train.seed)

    device = get_device()
    print(f"[Device] {device}")

    exp_dir = os.path.join(cfg.train.output_dir, cfg.train.exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    vis_dir = os.path.join(exp_dir, "visualizations")
    curve_dir = os.path.join(exp_dir, "curves")

    ensure_dir(exp_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(vis_dir)
    ensure_dir(curve_dir)

    train_tf = build_train_transforms(cfg)
    val_tf = build_eval_transforms(cfg)

    train_dataset = GOT10KTrackingDataset(
        cfg=cfg,
        split="train",
        transform=train_tf,
        normalize=False,
    )
    val_dataset = GOT10KTrackingDataset(
        cfg=cfg,
        split="val",
        transform=val_tf,
        normalize=False,
    )

    num_workers = get_num_workers(cfg)
    pin_memory = bool(getattr(cfg.train, "pin_memory", True))
    persistent_workers = num_workers > 0
    prefetch_factor = int(getattr(cfg.train, "prefetch_factor", 2)) if num_workers > 0 else None

    train_loader_kwargs = dict(
        dataset=train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=persistent_workers,
    )
    if prefetch_factor is not None:
        train_loader_kwargs["prefetch_factor"] = prefetch_factor

    val_loader_kwargs = dict(
        dataset=val_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=persistent_workers,
    )
    if prefetch_factor is not None:
        val_loader_kwargs["prefetch_factor"] = prefetch_factor

    train_loader = DataLoader(**train_loader_kwargs)
    val_loader = DataLoader(**val_loader_kwargs)

    model = build_smtrack_sair_from_config(cfg).to(device)
    criterion = build_tracking_loss_from_config(cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=(0.9, 0.999),
    )

    warmup_epochs = int(getattr(cfg.train, "warmup_epochs", 5))
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        base_lr=cfg.train.lr,
        min_lr=cfg.train.min_lr,
        total_epochs=cfg.train.epochs,
        warmup_epochs=warmup_epochs,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.train.amp and device.type == "cuda"))

    print(f"[Model] parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"[Train Dataset] {len(train_dataset):,}")
    print(f"[Val Dataset] {len(val_dataset):,}")
    print(f"[Batch Size] {cfg.train.batch_size}")
    print(f"[Num Workers] {num_workers}")
    print(f"[Warmup Epochs] {warmup_epochs}")
    print(f"[Temporal Unroll cfg] {get_temporal_unroll(cfg)}")
    print(f"[State Detach Interval] {get_state_detach_interval(cfg)}")
    print(f"[Use Template Update Training] {get_use_template_update_training(cfg)}")
    print(f"[Train Template Update Interval] {get_train_template_update_interval(cfg)}")
    print(f"[Temporal Loss Type] {cfg.train.temporal_loss_type}")
    print(f"[Temporal Loss Weights] {cfg.train.temporal_loss_weights}")
    print(f"[Use State Stability] {get_use_state_stability(cfg)}")
    print(f"[State Clip Value] {get_state_clip_value(cfg)}")
    print(f"[State Norm Clip Value] {get_state_norm_clip_value(cfg)}")
    print(f"[State Reset Threshold] {get_state_reset_threshold(cfg)}")

    start_epoch, history, best_val_iou, resumed, resume_path = try_resume_training(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        exp_dir=exp_dir,
        ckpt_dir=ckpt_dir,
        device=device,
    )

    if resumed:
        print(f"[Resume] Resumed from: {resume_path}")
    else:
        print("[Resume] No latest checkpoint found. Start training from scratch.")

    if start_epoch > cfg.train.epochs:
        print(
            f"[Info] start_epoch({start_epoch}) > total_epochs({cfg.train.epochs}). "
            "학습이 이미 끝난 상태입니다."
        )
        print(f"Best validation IoU: {best_val_iou:.4f}")
        print(f"Artifacts saved to: {exp_dir}")
        return

    global_start_time = time.time()

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        print("\n" + "=" * 120)
        print(f"[Epoch {epoch:03d}/{cfg.train.epochs:03d}] START")
        print("=" * 120)

        epoch_start = time.time()

        train_stats = train_one_epoch(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            loader=train_loader,
            device=device,
            cfg=cfg,
            epoch=epoch,
            total_epochs=cfg.train.epochs,
            epoch_start_time=epoch_start,
            preview_dir=vis_dir,
        )

        val_stats = validate_one_epoch(
            model=model,
            criterion=criterion,
            loader=val_loader,
            device=device,
            cfg=cfg,
            epoch=epoch,
            total_epochs=cfg.train.epochs,
            preview_dir=vis_dir,
        )

        scheduler.step()

        epoch_time = time.time() - epoch_start
        completed_epochs = epoch
        total_elapsed = time.time() - global_start_time
        remaining = (total_elapsed / max(completed_epochs - start_epoch + 1, 1)) * (cfg.train.epochs - epoch)

        history["train_loss"].append(train_stats["loss"])
        history["train_cls"].append(train_stats["cls"])
        history["train_l1"].append(train_stats["l1"])
        history["train_giou"].append(train_stats["giou"])
        history["train_iou"].append(train_stats["iou"])
        history["train_score"].append(train_stats["score"])
        history["train_seq_len"].append(train_stats["seq_len"])
        history["train_state_norm"].append(train_stats["state_norm"])

        history["val_loss"].append(val_stats["loss"])
        history["val_cls"].append(val_stats["cls"])
        history["val_l1"].append(val_stats["l1"])
        history["val_giou"].append(val_stats["giou"])
        history["val_iou"].append(val_stats["iou"])
        history["val_score"].append(val_stats["score"])
        history["val_seq_len"].append(val_stats["seq_len"])
        history["val_state_norm"].append(val_stats["state_norm"])

        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        save_history_json(history, os.path.join(exp_dir, "history.json"))
        save_training_curves(history, curve_dir)

        print("-" * 120)
        print(
            f"[Epoch {epoch:03d}/{cfg.train.epochs:03d}] "
            f"Time {format_time(epoch_time)} | "
            f"Total Elapsed {format_time(total_elapsed)} | "
            f"Remaining {format_time(remaining)}"
        )
        print(
            f"[Train] Loss {train_stats['loss']:.4f} | "
            f"Cls {train_stats['cls']:.4f} | "
            f"L1 {train_stats['l1']:.4f} | "
            f"GIoU {train_stats['giou']:.4f} | "
            f"IoU {train_stats['iou']:.4f} | "
            f"Score {train_stats['score']:.4f} | "
            f"SeqLen {train_stats['seq_len']:.2f} | "
            f"StateNorm {train_stats['state_norm']:.4f} | "
            f"Skipped {train_stats['skipped_batches']}"
        )
        print(
            f"[Valid] Loss {val_stats['loss']:.4f} | "
            f"Cls {val_stats['cls']:.4f} | "
            f"L1 {val_stats['l1']:.4f} | "
            f"GIoU {val_stats['giou']:.4f} | "
            f"IoU {val_stats['iou']:.4f} | "
            f"Score {val_stats['score']:.4f} | "
            f"SeqLen {val_stats['seq_len']:.2f} | "
            f"StateNorm {val_stats['state_norm']:.4f} | "
            f"Skipped {val_stats['skipped_batches']}"
        )
        print(f"[LR] {optimizer.param_groups[0]['lr']:.6e}")
        print("-" * 120)

        latest_path = os.path.join(ckpt_dir, "latest.pth")
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            history=history,
            save_path=latest_path,
        )

        epoch_path = os.path.join(
            ckpt_dir,
            f"epoch_{epoch:03d}_valIoU_{val_stats['iou']:.4f}_valLoss_{val_stats['loss']:.4f}.pth",
        )
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            history=history,
            save_path=epoch_path,
        )

        if val_stats["iou"] > best_val_iou:
            best_val_iou = val_stats["iou"]
            best_path = os.path.join(ckpt_dir, "best.pth")
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                history=history,
                save_path=best_path,
            )
            print(f"[Best Updated] epoch={epoch:03d} | val_iou={best_val_iou:.4f}")

    print("\nTraining completed.")
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print(f"Artifacts saved to: {exp_dir}")


if __name__ == "__main__":
    main()