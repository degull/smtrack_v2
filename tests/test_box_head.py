# tests/test_box_head.py

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import torch

from configs.default import get_config
from models.patch_embed import build_patch_embed_from_config
from models.tgsn import build_tgsn_from_config
from models.sasm_backbone import build_sasm_backbone_from_config
from models.sa_assm import build_sa_assm_from_config
from models.air import build_air_from_config
from models.box_head import BoxHead, build_box_head_from_config
from utils.dummy_input import get_dummy_template_search
from utils.shape_debug import assert_shape, print_tensor


def test_box_head_basic_shapes():
    cfg = get_config()
    model = build_box_head_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)

    pred_boxes, pred_scores, aux = model(x, return_aux=True)

    print("\n=== test_box_head_basic_shapes ===")
    print_tensor(x, "input_tokens")
    print_tensor(pred_boxes, "pred_boxes")
    print_tensor(pred_scores, "pred_scores")

    assert_shape(pred_boxes, [2, 4], "pred_boxes")
    assert_shape(pred_scores, [2, 1], "pred_scores")

    assert_shape(aux["token_logits"], [2, 256, 1], "token_logits")
    assert_shape(aux["token_weights"], [2, 256, 1], "token_weights")
    assert_shape(aux["pooled"], [2, cfg.model.embed_dim], "pooled")

    print("PASS: box head basic shapes")


def test_box_head_bbox_range():
    cfg = get_config()
    model = build_box_head_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    pred_boxes, _, _ = model(x, return_aux=True)

    print("\n=== test_box_head_bbox_range ===")
    print("bbox min:", pred_boxes.min().item())
    print("bbox max:", pred_boxes.max().item())

    assert pred_boxes.min().item() >= 0.0, "bbox must be >= 0"
    assert pred_boxes.max().item() <= 1.0, "bbox must be <= 1"

    print("PASS: bbox value range [0,1]")


def test_box_head_token_weight_sum():
    cfg = get_config()
    model = build_box_head_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    _, _, aux = model(x, return_aux=True)

    token_weights = aux["token_weights"]  # [B, N, 1]
    weight_sum = token_weights.sum(dim=1)  # [B, 1]

    print("\n=== test_box_head_token_weight_sum ===")
    print("weight_sum:", weight_sum)

    assert torch.allclose(
        weight_sum,
        torch.ones_like(weight_sum),
        atol=1e-5,
        rtol=1e-4,
    ), "token weights must sum to 1"

    print("PASS: token weight normalization")


def test_box_head_score_output():
    cfg = get_config()
    model = build_box_head_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    _, pred_scores, _ = model(x, return_aux=True)

    print("\n=== test_box_head_score_output ===")
    print_tensor(pred_scores, "pred_scores")

    assert_shape(pred_scores, [2, 1], "pred_scores")

    print("PASS: score output shape")


def test_box_head_integration_pipeline():
    cfg = get_config()

    patch_embed = build_patch_embed_from_config(cfg)
    tgsn = build_tgsn_from_config(cfg)
    backbone = build_sasm_backbone_from_config(cfg)
    sa_assm = build_sa_assm_from_config(cfg)
    air = build_air_from_config(cfg)
    box_head = build_box_head_from_config(cfg)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        channels=cfg.model.in_chans,
    )

    z_tokens, x_tokens, z_grid, x_grid = patch_embed(template, search)
    refined_search, _ = tgsn(z_tokens, x_tokens, return_aux=True)
    backbone_out, h_list, _ = backbone(refined_search, h_prev_list=None, return_aux=True)
    sa_out, _ = sa_assm(backbone_out, return_aux=True)
    air_out, _ = air(sa_out, return_aux=True)
    pred_boxes, pred_scores, aux = box_head(air_out, return_aux=True)

    print("\n=== test_box_head_integration_pipeline ===")
    print_tensor(z_tokens, "template_tokens")
    print_tensor(x_tokens, "search_tokens")
    print_tensor(refined_search, "refined_search")
    print_tensor(backbone_out, "backbone_output")
    print_tensor(sa_out, "sa_assm_output")
    print_tensor(air_out, "air_output")
    print_tensor(pred_boxes, "pred_boxes")
    print_tensor(pred_scores, "pred_scores")

    assert z_grid == (8, 8)
    assert x_grid == (16, 16)

    assert_shape(pred_boxes, [2, 4], "pred_boxes")
    assert_shape(pred_scores, [2, 1], "pred_scores")

    assert len(h_list) == cfg.model.num_sasm_blocks
    for i, h in enumerate(h_list):
        assert_shape(h, [2, 256, cfg.model.hidden_dim], f"h_list[{i}]")

    assert_shape(aux["token_weights"], [2, 256, 1], "token_weights")

    print("PASS: full pipeline integration")


def test_box_head_with_real_dataset_sample():
    """
    Optional real-data integration test.
    """
    print("\n=== test_box_head_with_real_dataset_sample ===")

    try:
        from datasets.tracking_dataset import GOT10KTrackingDataset
    except Exception as e:
        print(f"SKIP: cannot import dataset module: {e}")
        return

    cfg = get_config()

    try:
        dataset = GOT10KTrackingDataset(cfg, split="train", transform=None, normalize=True)
        sample = dataset[0]
    except Exception as e:
        print(f"SKIP: cannot load dataset sample: {e}")
        return

    template = sample["template"].unsqueeze(0)
    search = sample["search"].unsqueeze(0)

    patch_embed = build_patch_embed_from_config(cfg)
    tgsn = build_tgsn_from_config(cfg)
    backbone = build_sasm_backbone_from_config(cfg)
    sa_assm = build_sa_assm_from_config(cfg)
    air = build_air_from_config(cfg)
    box_head = build_box_head_from_config(cfg)

    z_tokens, x_tokens, _, _ = patch_embed(template, search)
    refined_search, _ = tgsn(z_tokens, x_tokens, return_aux=True)
    backbone_out, _, _ = backbone(refined_search, h_prev_list=None, return_aux=True)
    sa_out, _ = sa_assm(backbone_out, return_aux=True)
    air_out, _ = air(sa_out, return_aux=True)
    pred_boxes, pred_scores, _ = box_head(air_out, return_aux=True)

    print_tensor(pred_boxes, "real_pred_boxes")
    print_tensor(pred_scores, "real_pred_scores")

    assert_shape(pred_boxes, [1, 4], "real_pred_boxes")
    assert_shape(pred_scores, [1, 1], "real_pred_scores")

    print("PASS: box head with real dataset sample")


if __name__ == "__main__":
    print("Running BoxHead tests...")

    test_box_head_basic_shapes()
    test_box_head_bbox_range()
    test_box_head_token_weight_sum()
    test_box_head_score_output()
    test_box_head_integration_pipeline()
    test_box_head_with_real_dataset_sample()

    print("\nAll BoxHead tests completed.")