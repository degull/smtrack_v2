# tests/test_sa_assm.py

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
from models.sa_assm import SAAssm, build_sa_assm_from_config
from utils.dummy_input import get_dummy_template_search
from utils.shape_debug import assert_shape, print_tensor


def test_sa_assm_basic_shapes():
    cfg = get_config()
    model = build_sa_assm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    y, aux = model(x, return_aux=True)

    print("\n=== test_sa_assm_basic_shapes ===")
    print_tensor(x, "input_tokens")
    print_tensor(y, "output_tokens")

    assert_shape(x, [2, 256, cfg.model.embed_dim], "input_tokens")
    assert_shape(y, [2, 256, cfg.model.embed_dim], "output_tokens")

    assert_shape(aux["token_scores"], [2, 256], "token_scores")
    assert_shape(aux["topk_indices"], [2, cfg.model.sa_assm_num_tokens], "topk_indices")
    assert_shape(aux["selected_tokens"], [2, cfg.model.sa_assm_num_tokens, cfg.model.embed_dim], "selected_tokens")
    assert_shape(aux["attn_scores"], [2, 256, cfg.model.sa_assm_num_tokens], "attn_scores")
    assert_shape(aux["attn"], [2, 256, cfg.model.sa_assm_num_tokens], "attn")
    assert_shape(aux["context"], [2, 256, cfg.model.embed_dim], "context")
    assert_shape(aux["gate"], [2, 256, cfg.model.embed_dim], "gate")

    print("PASS: SA-ASSM basic shapes")


def test_sa_assm_topk_range():
    cfg = get_config()
    model = build_sa_assm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    _, aux = model(x, return_aux=True)

    topk_indices = aux["topk_indices"]

    print("\n=== test_sa_assm_topk_range ===")
    print("topk_indices min:", topk_indices.min().item())
    print("topk_indices max:", topk_indices.max().item())

    assert topk_indices.min().item() >= 0, "topk indices must be >= 0"
    assert topk_indices.max().item() < 256, "topk indices must be < N (256)"

    print("PASS: SA-ASSM top-k range")


def test_sa_assm_attention_row_sum():
    cfg = get_config()
    model = build_sa_assm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    _, aux = model(x, return_aux=True)

    attn = aux["attn"]  # [B, N, K]
    row_sum = attn.sum(dim=-1)  # [B, N]

    print("\n=== test_sa_assm_attention_row_sum ===")
    print("row_sum shape:", row_sum.shape)
    print("row_sum min  :", row_sum.min().item())
    print("row_sum max  :", row_sum.max().item())

    assert torch.allclose(
        row_sum,
        torch.ones_like(row_sum),
        atol=1e-5,
        rtol=1e-4,
    ), "Attention rows should sum to 1"

    print("PASS: SA-ASSM attention row sum")


def test_sa_assm_residual_behavior():
    cfg = get_config()
    model = build_sa_assm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    y, aux = model(x, return_aux=True)

    print("\n=== test_sa_assm_residual_behavior ===")
    print("gamma:", aux["gamma"].item())

    diff = (y - x).abs().mean().item()
    print("mean |y - x|:", diff)

    # gamma is initialized to 0, so output should initially equal input
    assert torch.allclose(
        y,
        x,
        atol=1e-6,
        rtol=1e-6,
    ), "With gamma initialized to 0, output should initially equal input"

    print("PASS: SA-ASSM residual initialization")


def test_sa_assm_without_gate():
    cfg = get_config()

    model = SAAssm(
        dim=cfg.model.embed_dim,
        state_dim=cfg.model.sa_assm_state_dim,
        num_tokens=cfg.model.sa_assm_num_tokens,
        expand_ratio=cfg.model.sa_assm_expand_ratio,
        act_layer=cfg.model.act_layer,
        drop=cfg.model.drop_rate,
        qkv_bias=True,
        use_gate=False,
        temperature=1.0,
    )

    x = torch.randn(2, 256, cfg.model.embed_dim)
    y, aux = model(x, return_aux=True)

    print("\n=== test_sa_assm_without_gate ===")
    print_tensor(y, "output_tokens_no_gate")

    assert_shape(y, [2, 256, cfg.model.embed_dim], "output_tokens_no_gate")
    assert "gate" not in aux, "gate should not exist when use_gate=False"

    print("PASS: SA-ASSM no-gate mode")


def test_sa_assm_patch_tgsn_backbone_integration():
    cfg = get_config()

    patch_embed = build_patch_embed_from_config(cfg)
    tgsn = build_tgsn_from_config(cfg)
    backbone = build_sasm_backbone_from_config(cfg)
    sa_assm = build_sa_assm_from_config(cfg)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        channels=cfg.model.in_chans,
    )

    z_tokens, x_tokens, z_grid, x_grid = patch_embed(template, search)
    refined_search, _ = tgsn(z_tokens, x_tokens, return_aux=True)
    backbone_out, h_list, _ = backbone(refined_search, h_prev_list=None, return_aux=True)
    sa_out, aux = sa_assm(backbone_out, return_aux=True)

    print("\n=== test_sa_assm_patch_tgsn_backbone_integration ===")
    print_tensor(z_tokens, "template_tokens")
    print_tensor(x_tokens, "search_tokens")
    print_tensor(refined_search, "refined_search")
    print_tensor(backbone_out, "backbone_output")
    print_tensor(sa_out, "sa_assm_output")

    assert z_grid == (8, 8), f"Expected template grid (8, 8), got {z_grid}"
    assert x_grid == (16, 16), f"Expected search grid (16, 16), got {x_grid}"

    assert_shape(z_tokens, [2, 64, cfg.model.embed_dim], "template_tokens")
    assert_shape(x_tokens, [2, 256, cfg.model.embed_dim], "search_tokens")
    assert_shape(refined_search, [2, 256, cfg.model.embed_dim], "refined_search")
    assert_shape(backbone_out, [2, 256, cfg.model.embed_dim], "backbone_output")
    assert_shape(sa_out, [2, 256, cfg.model.embed_dim], "sa_assm_output")

    assert len(h_list) == cfg.model.num_sasm_blocks
    for i, h in enumerate(h_list):
        assert_shape(h, [2, 256, cfg.model.hidden_dim], f"h_list[{i}]")

    assert_shape(aux["topk_indices"], [2, cfg.model.sa_assm_num_tokens], "topk_indices")
    assert_shape(aux["attn"], [2, 256, cfg.model.sa_assm_num_tokens], "attn")

    print("PASS: patch embed + TGSN + backbone + SA-ASSM integration")


def test_sa_assm_with_real_dataset_sample():
    """
    Optional real-data integration test.
    """
    print("\n=== test_sa_assm_with_real_dataset_sample ===")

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

    template = sample["template"].unsqueeze(0)
    search = sample["search"].unsqueeze(0)

    patch_embed = build_patch_embed_from_config(cfg)
    tgsn = build_tgsn_from_config(cfg)
    backbone = build_sasm_backbone_from_config(cfg)
    sa_assm = build_sa_assm_from_config(cfg)

    z_tokens, x_tokens, _, _ = patch_embed(template, search)
    refined_search, _ = tgsn(z_tokens, x_tokens, return_aux=True)
    backbone_out, _, _ = backbone(refined_search, h_prev_list=None, return_aux=True)
    sa_out, aux = sa_assm(backbone_out, return_aux=True)

    print_tensor(z_tokens, "real_template_tokens")
    print_tensor(x_tokens, "real_search_tokens")
    print_tensor(refined_search, "real_refined_search")
    print_tensor(backbone_out, "real_backbone_output")
    print_tensor(sa_out, "real_sa_assm_output")

    assert_shape(z_tokens, [1, 64, cfg.model.embed_dim], "real_template_tokens")
    assert_shape(x_tokens, [1, 256, cfg.model.embed_dim], "real_search_tokens")
    assert_shape(refined_search, [1, 256, cfg.model.embed_dim], "real_refined_search")
    assert_shape(backbone_out, [1, 256, cfg.model.embed_dim], "real_backbone_output")
    assert_shape(sa_out, [1, 256, cfg.model.embed_dim], "real_sa_assm_output")

    assert_shape(aux["topk_indices"], [1, cfg.model.sa_assm_num_tokens], "real_topk_indices")
    assert_shape(aux["attn"], [1, 256, cfg.model.sa_assm_num_tokens], "real_attn")

    print("PASS: SA-ASSM with real dataset sample")


if __name__ == "__main__":
    print("Running SA-ASSM tests...")

    test_sa_assm_basic_shapes()
    test_sa_assm_topk_range()
    test_sa_assm_attention_row_sum()
    test_sa_assm_residual_behavior()
    test_sa_assm_without_gate()
    test_sa_assm_patch_tgsn_backbone_integration()
    test_sa_assm_with_real_dataset_sample()

    print("\nAll SA-ASSM tests completed.")