from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from configs.default import get_config
from datasets.transforms import build_eval_transforms
from models.patch_embed import build_patch_embed_from_config
from models.tgsn_v3 import build_tgsn_from_config
from tools.infer import sample_target, ensure_pil_rgb


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_cli_value(value: str) -> Any:
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower == "none":
        return None
    try:
        if any(ch in value for ch in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value


def cast_to_existing_type(value: str, existing: Any) -> Any:
    if existing is None:
        return parse_cli_value(value)
    if isinstance(existing, bool):
        return value.lower() in ("true", "1", "yes", "y")
    if isinstance(existing, int) and not isinstance(existing, bool):
        return int(float(value))
    if isinstance(existing, float):
        return float(value)
    if isinstance(existing, str):
        return value
    return parse_cli_value(value)


def apply_opts_to_cfg(cfg: Any, opts: List[str] | None) -> None:
    if opts is None:
        return
    if len(opts) % 2 != 0:
        raise ValueError("--opts must be KEY VALUE pairs")

    for i in range(0, len(opts), 2):
        key = opts[i]
        value = opts[i + 1]

        keys = key.split(".")
        obj = cfg
        for k in keys[:-1]:
            obj = getattr(obj, k)

        leaf = keys[-1]
        if hasattr(obj, leaf):
            new_value = cast_to_existing_type(value, getattr(obj, leaf))
        else:
            new_value = parse_cli_value(value)

        setattr(obj, leaf, new_value)
        print(f"[opts] {key} = {new_value} (type={type(new_value).__name__})")


def list_image_files(seq_dir: str) -> List[str]:
    files = []
    for name in sorted(os.listdir(seq_dir)):
        if name.lower().endswith(IMG_EXTS):
            files.append(os.path.join(seq_dir, name))
    return files


def load_gt_boxes(gt_path: str) -> np.ndarray:
    if not os.path.isfile(gt_path):
        raise FileNotFoundError(f"groundtruth.txt not found: {gt_path}")

    boxes = []
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            line = line.replace("\t", ",").replace(" ", ",")
            parts = [p for p in line.split(",") if p != ""]
            if len(parts) < 4:
                continue
            x, y, w, h = map(float, parts[:4])
            boxes.append([x, y, w, h])

    if len(boxes) == 0:
        raise RuntimeError(f"No valid GT boxes found in {gt_path}")

    return np.array(boxes, dtype=np.float32)


def box_xywh_to_crop_cxcywh_norm(
    box_xywh: np.ndarray,
    crop_info: Dict[str, float],
) -> np.ndarray:
    crop_x1 = crop_info["crop_x1"]
    crop_y1 = crop_info["crop_y1"]
    crop_size = max(float(crop_info["crop_size"]), 1e-6)

    x, y, w, h = box_xywh.astype(np.float32)
    cx = x + 0.5 * w
    cy = y + 0.5 * h

    cx_norm = (cx - crop_x1) / crop_size
    cy_norm = (cy - crop_y1) / crop_size
    w_norm = w / crop_size
    h_norm = h / crop_size

    out = np.array([cx_norm, cy_norm, w_norm, h_norm], dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def cxcywh_norm_to_xyxy_pixel(box: np.ndarray, size: int) -> List[float]:
    cx, cy, w, h = box.astype(np.float32)
    x1 = (cx - 0.5 * w) * size
    y1 = (cy - 0.5 * h) * size
    x2 = (cx + 0.5 * w) * size
    y2 = (cy + 0.5 * h) * size
    return [float(x1), float(y1), float(x2), float(y2)]


def build_token_mask_from_box(
    box_cxcywh_norm: np.ndarray,
    grid_hw: Tuple[int, int],
) -> np.ndarray:
    gh, gw = grid_hw
    cx, cy, bw, bh = box_cxcywh_norm.astype(np.float32)

    ys = (np.arange(gh, dtype=np.float32) + 0.5) / float(gh)
    xs = (np.arange(gw, dtype=np.float32) + 0.5) / float(gw)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    x1 = cx - 0.5 * bw
    y1 = cy - 0.5 * bh
    x2 = cx + 0.5 * bw
    y2 = cy + 0.5 * bh

    mask = (
        (xx >= x1) &
        (xx <= x2) &
        (yy >= y1) &
        (yy <= y2)
    ).astype(np.float32)

    if mask.sum() < 0.5:
        cx_idx = int(np.clip(cx * gw, 0, gw - 1))
        cy_idx = int(np.clip(cy * gh, 0, gh - 1))
        mask[:] = 0.0
        mask[cy_idx, cx_idx] = 1.0

    return mask


def denorm_image_tensor(x: torch.Tensor, mean, std) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    x = x * std_t + mean_t
    return x.clamp(0.0, 1.0)


def tensor_to_numpy_img(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu().clamp(0.0, 1.0)
    x = x.permute(1, 2, 0).numpy()
    return x


def normalize_map(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    x = x - x.min()
    x = x / x.max().clamp(min=1e-6)
    return x


def make_overlay(image_np: np.ndarray, heatmap_np: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    cmap = plt.get_cmap("jet")
    heat_rgb = cmap(heatmap_np)[..., :3]
    overlay = (1.0 - alpha) * image_np + alpha * heat_rgb
    return np.clip(overlay, 0.0, 1.0)


def save_np_image(np_img: np.ndarray, save_path: str) -> None:
    Image.fromarray((np_img * 255).astype(np.uint8)).save(save_path)


def save_crop_with_box(np_img: np.ndarray, box_xyxy: List[float], save_path: str, title: str) -> None:
    pil = Image.fromarray((np_img * 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    draw.rectangle(box_xyxy, outline=(0, 255, 0), width=3)
    draw.text((6, 6), title, fill=(255, 255, 255))
    pil.save(save_path)


def draw_token_points(
    np_img: np.ndarray,
    token_indices: np.ndarray,
    grid_hw: Tuple[int, int],
    out_size: int,
    save_path: str,
    box_xyxy: List[float],
    title: str,
) -> None:
    pil = Image.fromarray((np_img * 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    draw.rectangle(box_xyxy, outline=(0, 255, 0), width=3)

    gh, gw = grid_hw
    patch_h = out_size / gh
    patch_w = out_size / gw

    for rank, idx in enumerate(token_indices.tolist()):
        r = int(idx) // gw
        c = int(idx) % gw
        cx = (c + 0.5) * patch_w
        cy = (r + 0.5) * patch_h
        rr = 5 if rank == 0 else 4
        color = (255, 0, 0) if rank == 0 else (255, 255, 0)
        draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=color)
        draw.text((cx + 3, cy + 3), str(rank + 1), fill=color)

    draw.text((6, 6), title, fill=(255, 255, 255))
    pil.save(save_path)


def save_heatmap_figure(map_2d: np.ndarray, title: str, save_path: str) -> None:
    plt.figure(figsize=(5, 5))
    plt.imshow(map_2d, cmap="jet")
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def score_inside_outside(
    score_map: np.ndarray,
    box_xyxy: List[float],
) -> Tuple[float, float]:
    h, w = score_map.shape
    x1, y1, x2, y2 = box_xyxy

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    inside = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
    outside = ~inside

    inside_score = float(score_map[inside].mean()) if inside.any() else 0.0
    outside_score = float(score_map[outside].mean()) if outside.any() else 0.0
    return inside_score, outside_score


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_dir", type=str, required=True)
    parser.add_argument("--frame_idx", type=int, default=1)
    parser.add_argument("--save_dir", type=str, default="./tgsn_real_vis")
    parser.add_argument("--topk_vis", type=int, default=10)
    parser.add_argument("--opts", nargs="+", default=None)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    cfg = get_config()
    apply_opts_to_cfg(cfg, args.opts)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_paths = list_image_files(args.sequence_dir)
    gt_path = os.path.join(args.sequence_dir, "groundtruth.txt")
    gt_boxes = load_gt_boxes(gt_path)

    num_frames = min(len(image_paths), len(gt_boxes))
    if args.frame_idx < 1 or args.frame_idx >= num_frames:
        raise ValueError(f"frame_idx must be in [1, {num_frames - 1}]")

    eval_tf = build_eval_transforms(cfg)

    template_img = ensure_pil_rgb(Image.open(image_paths[0]).convert("RGB"))
    search_img_raw = ensure_pil_rgb(Image.open(image_paths[args.frame_idx]).convert("RGB"))

    template_box_xywh = gt_boxes[0].copy()
    search_box_xywh = gt_boxes[args.frame_idx].copy()

    template_crop, _ = sample_target(
        template_img,
        template_box_xywh,
        search_area_factor=cfg.data.template_factor,
        output_size=cfg.model.template_size,
    )
    search_crop, search_crop_info = sample_target(
        search_img_raw,
        search_box_xywh,
        search_area_factor=cfg.data.search_factor,
        output_size=cfg.model.search_size,
    )

    template_crop = ensure_pil_rgb(template_crop)
    search_crop = ensure_pil_rgb(search_crop)

    template_t, search_t = eval_tf(template_crop, search_crop)
    template_t = template_t.unsqueeze(0).to(device)
    search_t = search_t.unsqueeze(0).to(device)

    gt_crop_norm = box_xywh_to_crop_cxcywh_norm(search_box_xywh, search_crop_info)
    gt_crop_xyxy = cxcywh_norm_to_xyxy_pixel(gt_crop_norm, cfg.model.search_size)

    patch_embed = build_patch_embed_from_config(cfg).to(device)
    tgsn = build_tgsn_from_config(cfg).to(device)

    patch_embed.eval()
    tgsn.eval()

    print("TGSN class:", tgsn.__class__.__name__)
    print("TGSN module:", tgsn.__class__.__module__)
    print("TGSN source file:", inspect.getfile(tgsn.__class__))

    z_tokens, x_tokens, z_grid, x_grid = patch_embed(template_t, search_t)
    refined_search, aux = tgsn(z_tokens, x_tokens, return_aux=True)

    print("aux keys:", list(aux.keys()))

    scores = aux["scores"].squeeze(0)  # [Ns, Nt]

    raw_scores_tensor = aux.get("raw_scores", aux["scores"])
    raw_scores = raw_scores_tensor.squeeze(0)

    attn = aux["attn"].squeeze(0)

    similarity_tensor = aux.get("similarity", aux.get("aggregated_similarity"))
    if similarity_tensor is None:
        raise KeyError("Neither 'similarity' nor 'aggregated_similarity' exists in aux.")
    similarity = similarity_tensor.squeeze(0).squeeze(-1)

    agg_similarity_tensor = aux.get("aggregated_similarity", aux.get("similarity"))
    if agg_similarity_tensor is None:
        raise KeyError("Neither 'aggregated_similarity' nor 'similarity' exists in aux.")
    agg_similarity = agg_similarity_tensor.squeeze(0).squeeze(-1)

    gate = aux["gate"].squeeze(0).squeeze(-1)

    if "template_weights" in aux:
        template_weights = aux["template_weights"].squeeze(0).squeeze(-1)
    else:
        template_weights = torch.ones(scores.shape[-1], device=scores.device, dtype=scores.dtype)
        template_weights = template_weights / template_weights.sum().clamp(min=1e-6)

    gh, gw = x_grid
    sim_map = normalize_map(similarity.view(gh, gw))
    gate_map = normalize_map(gate.view(gh, gw))
    agg_sim_map = normalize_map(agg_similarity.view(gh, gw))

    sim_up = F.interpolate(
        sim_map.unsqueeze(0).unsqueeze(0),
        size=(cfg.model.search_size, cfg.model.search_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    gate_up = F.interpolate(
        gate_map.unsqueeze(0).unsqueeze(0),
        size=(cfg.model.search_size, cfg.model.search_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    agg_sim_up = F.interpolate(
        agg_sim_map.unsqueeze(0).unsqueeze(0),
        size=(cfg.model.search_size, cfg.model.search_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    score_token = scores.max(dim=-1).values
    raw_score_token = raw_scores.max(dim=-1).values
    attn_entropy = -(attn.clamp(min=1e-8) * attn.clamp(min=1e-8).log()).sum(dim=-1)

    score_map = normalize_map(score_token.view(gh, gw))
    raw_score_map = normalize_map(raw_score_token.view(gh, gw))
    entropy_map = normalize_map(attn_entropy.view(gh, gw))

    gt_token_mask = build_token_mask_from_box(gt_crop_norm, x_grid)
    gt_token_mask_flat = torch.from_numpy(gt_token_mask.reshape(-1)).to(gate.device)

    gate_for_loss = gate.clamp(1e-6, 1.0 - 1e-6)
    loc_bce_gate = F.binary_cross_entropy(gate_for_loss, gt_token_mask_flat)

    score_token_prob = score_token.clamp(min=1e-6)
    score_token_prob = score_token_prob / score_token_prob.max().clamp(min=1e-6)
    score_token_prob = score_token_prob.clamp(1e-6, 1.0 - 1e-6)
    loc_bce_scoremax = F.binary_cross_entropy(score_token_prob, gt_token_mask_flat)

    sim_token_prob = similarity.sigmoid().clamp(1e-6, 1.0 - 1e-6)
    loc_bce_similarity = F.binary_cross_entropy(sim_token_prob, gt_token_mask_flat)

    agg_sim_prob = agg_similarity.sigmoid().clamp(1e-6, 1.0 - 1e-6)
    loc_bce_agg_similarity = F.binary_cross_entropy(agg_sim_prob, gt_token_mask_flat)

    score_up = F.interpolate(
        score_map.unsqueeze(0).unsqueeze(0),
        size=(cfg.model.search_size, cfg.model.search_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    raw_score_up = F.interpolate(
        raw_score_map.unsqueeze(0).unsqueeze(0),
        size=(cfg.model.search_size, cfg.model.search_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    entropy_up = F.interpolate(
        entropy_map.unsqueeze(0).unsqueeze(0),
        size=(cfg.model.search_size, cfg.model.search_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    gt_mask_up = F.interpolate(
        torch.from_numpy(gt_token_mask).to(search_t.device).float().unsqueeze(0).unsqueeze(0),
        size=(cfg.model.search_size, cfg.model.search_size),
        mode="nearest",
    ).squeeze(0).squeeze(0)

    search_vis = denorm_image_tensor(search_t[0], cfg.data.mean, cfg.data.std)
    search_np = tensor_to_numpy_img(search_vis)

    sim_overlay = make_overlay(search_np, sim_up.cpu().numpy(), alpha=0.45)
    gate_overlay = make_overlay(search_np, gate_up.cpu().numpy(), alpha=0.45)
    score_overlay = make_overlay(search_np, score_up.cpu().numpy(), alpha=0.45)
    raw_score_overlay = make_overlay(search_np, raw_score_up.cpu().numpy(), alpha=0.45)
    entropy_overlay = make_overlay(search_np, entropy_up.cpu().numpy(), alpha=0.45)
    gtmask_overlay = make_overlay(search_np, gt_mask_up.cpu().numpy(), alpha=0.35)
    agg_sim_overlay = make_overlay(search_np, agg_sim_up.cpu().numpy(), alpha=0.45)

    save_np_image(np.array(template_crop).astype(np.float32) / 255.0, os.path.join(args.save_dir, "template_crop.png"))
    save_np_image(np.array(search_crop).astype(np.float32) / 255.0, os.path.join(args.save_dir, "search_crop_raw.png"))
    save_np_image(search_np, os.path.join(args.save_dir, "search_crop_tensor.png"))

    save_crop_with_box(search_np, gt_crop_xyxy, os.path.join(args.save_dir, "search_crop_tensor_with_gt.png"), f"Search Crop + GT (frame {args.frame_idx})")
    save_crop_with_box(sim_overlay, gt_crop_xyxy, os.path.join(args.save_dir, "similarity_overlay.png"), f"TGSN v3 Similarity + GT (frame {args.frame_idx})")
    save_crop_with_box(agg_sim_overlay, gt_crop_xyxy, os.path.join(args.save_dir, "aggregated_similarity_overlay.png"), f"TGSN v3 AggSimilarity + GT (frame {args.frame_idx})")
    save_crop_with_box(gate_overlay, gt_crop_xyxy, os.path.join(args.save_dir, "gate_overlay.png"), f"TGSN v3 Gate + GT (frame {args.frame_idx})")
    save_crop_with_box(score_overlay, gt_crop_xyxy, os.path.join(args.save_dir, "scoremax_overlay.png"), f"TGSN v3 MaxScore + GT (frame {args.frame_idx})")
    save_crop_with_box(raw_score_overlay, gt_crop_xyxy, os.path.join(args.save_dir, "raw_scoremax_overlay.png"), f"TGSN v3 RawMaxScore + GT (frame {args.frame_idx})")
    save_crop_with_box(entropy_overlay, gt_crop_xyxy, os.path.join(args.save_dir, "attn_entropy_overlay.png"), f"TGSN v3 AttnEntropy + GT (frame {args.frame_idx})")
    save_crop_with_box(gtmask_overlay, gt_crop_xyxy, os.path.join(args.save_dir, "gt_token_mask_overlay.png"), f"GT Token Mask + GT (frame {args.frame_idx})")

    topk_vis = max(1, min(int(args.topk_vis), similarity.numel()))
    topk_similarity_indices = torch.topk(similarity, k=topk_vis, dim=0).indices.cpu().numpy()
    topk_gate_indices = torch.topk(gate, k=topk_vis, dim=0).indices.cpu().numpy()
    topk_score_indices = torch.topk(score_token, k=topk_vis, dim=0).indices.cpu().numpy()
    topk_agg_similarity_indices = torch.topk(agg_similarity, k=topk_vis, dim=0).indices.cpu().numpy()

    draw_token_points(search_np, topk_similarity_indices, x_grid, cfg.model.search_size, os.path.join(args.save_dir, "topk_similarity_points.png"), gt_crop_xyxy, f"Top-{topk_vis} Similarity Tokens")
    draw_token_points(search_np, topk_agg_similarity_indices, x_grid, cfg.model.search_size, os.path.join(args.save_dir, "topk_agg_similarity_points.png"), gt_crop_xyxy, f"Top-{topk_vis} AggSimilarity Tokens")
    draw_token_points(search_np, topk_gate_indices, x_grid, cfg.model.search_size, os.path.join(args.save_dir, "topk_gate_points.png"), gt_crop_xyxy, f"Top-{topk_vis} Gate Tokens")
    draw_token_points(search_np, topk_score_indices, x_grid, cfg.model.search_size, os.path.join(args.save_dir, "topk_scoremax_points.png"), gt_crop_xyxy, f"Top-{topk_vis} MaxScore Tokens")

    save_heatmap_figure(sim_map.cpu().numpy(), "TGSN v3 Similarity Map (16x16)", os.path.join(args.save_dir, "similarity_map_16x16.png"))
    save_heatmap_figure(agg_sim_map.cpu().numpy(), "TGSN v3 Aggregated Similarity Map (16x16)", os.path.join(args.save_dir, "aggregated_similarity_map_16x16.png"))
    save_heatmap_figure(gate_map.cpu().numpy(), "TGSN v3 Gate Map (16x16)", os.path.join(args.save_dir, "gate_map_16x16.png"))
    save_heatmap_figure(score_map.cpu().numpy(), "TGSN v3 MaxScore Map (16x16)", os.path.join(args.save_dir, "scoremax_map_16x16.png"))
    save_heatmap_figure(raw_score_map.cpu().numpy(), "TGSN v3 Raw MaxScore Map (16x16)", os.path.join(args.save_dir, "raw_scoremax_map_16x16.png"))
    save_heatmap_figure(entropy_map.cpu().numpy(), "TGSN v3 Attention Entropy Map (16x16)", os.path.join(args.save_dir, "attn_entropy_map_16x16.png"))
    save_heatmap_figure(gt_token_mask, "GT Token Mask (16x16)", os.path.join(args.save_dir, "gt_token_mask_16x16.png"))

    sim_in, sim_out = score_inside_outside(sim_up.cpu().numpy(), gt_crop_xyxy)
    agg_sim_in, agg_sim_out = score_inside_outside(agg_sim_up.cpu().numpy(), gt_crop_xyxy)
    gate_in, gate_out = score_inside_outside(gate_up.cpu().numpy(), gt_crop_xyxy)
    score_in, score_out = score_inside_outside(score_up.cpu().numpy(), gt_crop_xyxy)
    raw_score_in, raw_score_out = score_inside_outside(raw_score_up.cpu().numpy(), gt_crop_xyxy)
    entropy_in, entropy_out = score_inside_outside(entropy_up.cpu().numpy(), gt_crop_xyxy)

    metrics = {
        "sequence_dir": args.sequence_dir,
        "frame_idx": int(args.frame_idx),
        "template_grid": list(z_grid),
        "search_grid": list(x_grid),
        "template_tokens_shape": list(z_tokens.shape),
        "search_tokens_shape": list(x_tokens.shape),
        "refined_search_shape": list(refined_search.shape),
        "scores_shape": list(aux["scores"].shape),
        "raw_scores_shape": list(raw_scores_tensor.shape),
        "attn_shape": list(aux["attn"].shape),
        "topk_indices_shape": list(aux["topk_indices"].shape),
        "context_shape": list(aux["context"].shape),
        "similarity_shape": list(similarity_tensor.shape),
        "aggregated_similarity_shape": list(agg_similarity_tensor.shape),
        "gate_shape": list(aux["gate"].shape),
        "template_weights_shape": list(template_weights.shape),
        "similarity_inside": sim_in,
        "similarity_outside": sim_out,
        "aggregated_similarity_inside": agg_sim_in,
        "aggregated_similarity_outside": agg_sim_out,
        "gate_inside": gate_in,
        "gate_outside": gate_out,
        "scoremax_inside": score_in,
        "scoremax_outside": score_out,
        "raw_scoremax_inside": raw_score_in,
        "raw_scoremax_outside": raw_score_out,
        "attn_entropy_inside": entropy_in,
        "attn_entropy_outside": entropy_out,
        "loc_bce_gate": float(loc_bce_gate.item()),
        "loc_bce_scoremax": float(loc_bce_scoremax.item()),
        "loc_bce_similarity": float(loc_bce_similarity.item()),
        "loc_bce_agg_similarity": float(loc_bce_agg_similarity.item()),
        "topk_vis": int(topk_vis),
        "tgsn_class": tgsn.__class__.__name__,
        "tgsn_module": tgsn.__class__.__module__,
        "tgsn_source_file": inspect.getfile(tgsn.__class__),
        "aux_keys": list(aux.keys()),
    }

    with open(os.path.join(args.save_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 60)
    print("Sequence               :", args.sequence_dir)
    print("Frame idx              :", args.frame_idx)
    print("Template grid          :", z_grid)
    print("Search grid            :", x_grid)
    print("TGSN source file       :", inspect.getfile(tgsn.__class__))
    print("Similarity in/out      :", f"{sim_in:.4f} / {sim_out:.4f}")
    print("AggSimilarity in/out   :", f"{agg_sim_in:.4f} / {agg_sim_out:.4f}")
    print("Gate in/out            :", f"{gate_in:.4f} / {gate_out:.4f}")
    print("ScoreMax in/out        :", f"{score_in:.4f} / {score_out:.4f}")
    print("RawScoreMax in/out     :", f"{raw_score_in:.4f} / {raw_score_out:.4f}")
    print("Entropy in/out         :", f"{entropy_in:.4f} / {entropy_out:.4f}")
    print("Loc BCE gate           :", f"{loc_bce_gate.item():.6f}")
    print("Loc BCE scoremax       :", f"{loc_bce_scoremax.item():.6f}")
    print("Loc BCE similarity     :", f"{loc_bce_similarity.item():.6f}")
    print("Loc BCE agg similarity :", f"{loc_bce_agg_similarity.item():.6f}")
    print("[Saved]", args.save_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()