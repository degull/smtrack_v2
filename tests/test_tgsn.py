# tests/test_tgsn.py

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import torch

from configs.default import get_config
from models.patch_embed import build_patch_embed_from_config
from models.tgsn import TGSN, build_tgsn_from_config
from utils.dummy_input import get_dummy_template_search
from utils.shape_debug import assert_shape, print_tensor


def test_tgsn_basic_shapes():
    cfg = get_config()

    model = TGSN(
        dim=cfg.model.embed_dim,
        topk=cfg.model.tgsn_topk,
        temperature=cfg.model.tgsn_temp,
        qkv_bias=True,
        proj_drop=cfg.model.drop_rate,
        act_layer=cfg.model.act_layer,
        use_gate=True,
        return_attention=False,
    )

    template_tokens = torch.randn(2, 64, cfg.model.embed_dim)
    search_tokens = torch.randn(2, 256, cfg.model.embed_dim)

    refined_search, aux = model(template_tokens, search_tokens, return_aux=True)

    print("\n=== test_tgsn_basic_shapes ===")
    print_tensor(template_tokens, "template_tokens")
    print_tensor(search_tokens, "search_tokens")
    print_tensor(refined_search, "refined_search")

    assert_shape(template_tokens, [2, 64, cfg.model.embed_dim], "template_tokens")
    assert_shape(search_tokens, [2, 256, cfg.model.embed_dim], "search_tokens")
    assert_shape(refined_search, [2, 256, cfg.model.embed_dim], "refined_search")

    assert_shape(aux["scores"], [2, 256, 64], "scores")
    assert_shape(aux["attn"], [2, 256, 64], "attn")
    assert_shape(aux["topk_indices"], [2, 256, cfg.model.tgsn_topk], "topk_indices")
    assert_shape(aux["context"], [2, 256, cfg.model.embed_dim], "context")
    assert_shape(aux["gate"], [2, 256, cfg.model.embed_dim], "gate")

    print("PASS: basic TGSN shapes")


def test_tgsn_topk_range():
    cfg = get_config()
    model = build_tgsn_from_config(cfg)

    template_tokens = torch.randn(2, 64, cfg.model.embed_dim)
    search_tokens = torch.randn(2, 256, cfg.model.embed_dim)

    _, aux = model(template_tokens, search_tokens, return_aux=True)
    topk_indices = aux["topk_indices"]

    print("\n=== test_tgsn_topk_range ===")
    print("topk_indices min:", topk_indices.min().item())
    print("topk_indices max:", topk_indices.max().item())

    assert topk_indices.min().item() >= 0, "topk indices must be >= 0"
    assert topk_indices.max().item() < 64, "topk indices must be < Nt (64)"

    print("PASS: top-k index range check")


def test_tgsn_attention_row_sum():
    cfg = get_config()
    model = build_tgsn_from_config(cfg)

    template_tokens = torch.randn(2, 64, cfg.model.embed_dim)
    search_tokens = torch.randn(2, 256, cfg.model.embed_dim)

    _, aux = model(template_tokens, search_tokens, return_aux=True)
    attn = aux["attn"]  # [B, Ns, Nt]

    row_sum = attn.sum(dim=-1)  # [B, Ns]

    print("\n=== test_tgsn_attention_row_sum ===")
    print("row_sum shape:", row_sum.shape)
    print("row_sum min  :", row_sum.min().item())
    print("row_sum max  :", row_sum.max().item())

    assert torch.allclose(
        row_sum,
        torch.ones_like(row_sum),
        atol=1e-5,
        rtol=1e-4,
    ), "Attention rows should sum to 1"

    print("PASS: attention row sum")


def test_tgsn_patch_embed_integration():
    cfg = get_config()

    patch_embed = build_patch_embed_from_config(cfg)
    tgsn = build_tgsn_from_config(cfg)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        channels=cfg.model.in_chans,
    )

    z_tokens, x_tokens, z_grid, x_grid = patch_embed(template, search)
    refined_search, aux = tgsn(z_tokens, x_tokens, return_aux=True)

    print("\n=== test_tgsn_patch_embed_integration ===")
    print_tensor(z_tokens, "template_tokens_from_patch")
    print_tensor(x_tokens, "search_tokens_from_patch")
    print_tensor(refined_search, "refined_search")

    assert z_grid == (8, 8), f"Expected template grid (8, 8), got {z_grid}"
    assert x_grid == (16, 16), f"Expected search grid (16, 16), got {x_grid}"

    assert_shape(z_tokens, [2, 64, cfg.model.embed_dim], "template_tokens_from_patch")
    assert_shape(x_tokens, [2, 256, cfg.model.embed_dim], "search_tokens_from_patch")
    assert_shape(refined_search, [2, 256, cfg.model.embed_dim], "refined_search")

    assert_shape(aux["scores"], [2, 256, 64], "scores")
    assert_shape(aux["topk_indices"], [2, 256, cfg.model.tgsn_topk], "topk_indices")

    print("PASS: patch embed + TGSN integration")


def test_tgsn_residual_behavior():
    cfg = get_config()
    model = build_tgsn_from_config(cfg)

    template_tokens = torch.randn(2, 64, cfg.model.embed_dim)
    search_tokens = torch.randn(2, 256, cfg.model.embed_dim)

    refined_search, aux = model(template_tokens, search_tokens, return_aux=True)

    print("\n=== test_tgsn_residual_behavior ===")
    diff = (refined_search - search_tokens).abs().mean().item()
    print("gamma:", aux["gamma"].item())
    print("mean absolute residual diff:", diff)

    # gamma is initialized to 0, so initial output should be almost identical
    assert torch.allclose(
        refined_search,
        search_tokens,
        atol=1e-6,
        rtol=1e-6,
    ), "With gamma initialized to 0, refined_search should initially equal search_tokens"

    print("PASS: residual initialization behavior")


def test_tgsn_without_gate():
    cfg = get_config()

    model = TGSN(
        dim=cfg.model.embed_dim,
        topk=cfg.model.tgsn_topk,
        temperature=cfg.model.tgsn_temp,
        qkv_bias=True,
        proj_drop=cfg.model.drop_rate,
        act_layer=cfg.model.act_layer,
        use_gate=False,
        return_attention=False,
    )

    template_tokens = torch.randn(2, 64, cfg.model.embed_dim)
    search_tokens = torch.randn(2, 256, cfg.model.embed_dim)

    refined_search, aux = model(template_tokens, search_tokens, return_aux=True)

    print("\n=== test_tgsn_without_gate ===")
    print_tensor(refined_search, "refined_search_no_gate")

    assert_shape(refined_search, [2, 256, cfg.model.embed_dim], "refined_search_no_gate")
    assert "gate" not in aux, "gate should not exist when use_gate=False"

    print("PASS: no-gate mode")


def test_tgsn_with_real_dataset_sample():
    """
    Optional real-data integration test.
    """
    print("\n=== test_tgsn_with_real_dataset_sample ===")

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
        print(f"SKIP: cannot load real dataset sample: {e}")
        return

    template = sample["template"].unsqueeze(0)  # [1, 3, 128, 128]
    search = sample["search"].unsqueeze(0)      # [1, 3, 256, 256]

    patch_embed = build_patch_embed_from_config(cfg)
    tgsn = build_tgsn_from_config(cfg)

    z_tokens, x_tokens, _, _ = patch_embed(template, search)
    refined_search, aux = tgsn(z_tokens, x_tokens, return_aux=True)

    print_tensor(z_tokens, "real_template_tokens")
    print_tensor(x_tokens, "real_search_tokens")
    print_tensor(refined_search, "real_refined_search")

    assert_shape(z_tokens, [1, 64, cfg.model.embed_dim], "real_template_tokens")
    assert_shape(x_tokens, [1, 256, cfg.model.embed_dim], "real_search_tokens")
    assert_shape(refined_search, [1, 256, cfg.model.embed_dim], "real_refined_search")
    assert_shape(aux["scores"], [1, 256, 64], "real_scores")
    assert_shape(aux["topk_indices"], [1, 256, cfg.model.tgsn_topk], "real_topk_indices")

    print("PASS: TGSN with real dataset sample")


if __name__ == "__main__":
    print("Running TGSN tests...")

    test_tgsn_basic_shapes()
    test_tgsn_topk_range()
    test_tgsn_attention_row_sum()
    test_tgsn_patch_embed_integration()
    test_tgsn_residual_behavior()
    test_tgsn_without_gate()
    test_tgsn_with_real_dataset_sample()

    print("\nAll TGSN tests completed.")