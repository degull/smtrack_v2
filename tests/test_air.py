# tests/test_air.py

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
from models.air import AIR, build_air_from_config
from utils.dummy_input import get_dummy_template_search
from utils.shape_debug import assert_shape, print_tensor


def test_air_basic_shapes():
    cfg = get_config()
    model = build_air_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    y, aux = model(x, return_aux=True)

    print("\n=== test_air_basic_shapes ===")
    print_tensor(x, "input_tokens")
    print_tensor(y, "output_tokens")

    assert_shape(x, [2, 256, cfg.model.embed_dim], "input_tokens")
    assert_shape(y, [2, 256, cfg.model.embed_dim], "output_tokens")

    assert_shape(aux["attn_scores"], [2, 256, 256], "attn_scores")
    assert_shape(aux["attn"], [2, 256, 256], "attn")
    assert_shape(aux["global_context"], [2, 256, cfg.model.embed_dim], "global_context")
    assert_shape(aux["local_update"], [2, 256, cfg.model.embed_dim], "local_update")
    assert_shape(aux["fused_context"], [2, 256, cfg.model.embed_dim], "fused_context")
    assert_shape(aux["gate"], [2, 256, cfg.model.embed_dim], "gate")

    print("PASS: AIR basic shapes")


def test_air_attention_row_sum():
    cfg = get_config()
    model = build_air_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    _, aux = model(x, return_aux=True)

    attn = aux["attn"]  # [B, N, N]
    row_sum = attn.sum(dim=-1)  # [B, N]

    print("\n=== test_air_attention_row_sum ===")
    print("row_sum shape:", row_sum.shape)
    print("row_sum min  :", row_sum.min().item())
    print("row_sum max  :", row_sum.max().item())

    assert torch.allclose(
        row_sum,
        torch.ones_like(row_sum),
        atol=1e-5,
        rtol=1e-4,
    ), "Attention rows should sum to 1"

    print("PASS: AIR attention row sum")


def test_air_residual_behavior():
    cfg = get_config()
    model = build_air_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    y, aux = model(x, return_aux=True)

    print("\n=== test_air_residual_behavior ===")
    print("gamma:", aux["gamma"].item())

    diff = (y - x).abs().mean().item()
    print("mean |y - x|:", diff)

    # gamma initialized to 0 => output should initially equal input
    assert torch.allclose(
        y,
        x,
        atol=1e-6,
        rtol=1e-6,
    ), "With gamma initialized to 0, output should initially equal input"

    print("PASS: AIR residual initialization")


def test_air_without_gate():
    cfg = get_config()

    model = AIR(
        dim=cfg.model.embed_dim,
        hidden_dim=cfg.model.air_hidden_dim,
        act_layer=cfg.model.act_layer,
        drop=cfg.model.air_dropout,
        qk_dim=max(cfg.model.embed_dim // 2, 32),
        use_gate=False,
        temperature=1.0,
    )

    x = torch.randn(2, 256, cfg.model.embed_dim)
    y, aux = model(x, return_aux=True)

    print("\n=== test_air_without_gate ===")
    print_tensor(y, "output_tokens_no_gate")

    assert_shape(y, [2, 256, cfg.model.embed_dim], "output_tokens_no_gate")
    assert "gate" not in aux, "gate should not exist when use_gate=False"

    print("PASS: AIR no-gate mode")


def test_air_integration_pipeline():
    cfg = get_config()

    patch_embed = build_patch_embed_from_config(cfg)
    tgsn = build_tgsn_from_config(cfg)
    backbone = build_sasm_backbone_from_config(cfg)
    sa_assm = build_sa_assm_from_config(cfg)
    air = build_air_from_config(cfg)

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
    air_out, aux = air(sa_out, return_aux=True)

    print("\n=== test_air_integration_pipeline ===")
    print_tensor(z_tokens, "template_tokens")
    print_tensor(x_tokens, "search_tokens")
    print_tensor(refined_search, "refined_search")
    print_tensor(backbone_out, "backbone_output")
    print_tensor(sa_out, "sa_assm_output")
    print_tensor(air_out, "air_output")

    assert z_grid == (8, 8), f"Expected template grid (8, 8), got {z_grid}"
    assert x_grid == (16, 16), f"Expected search grid (16, 16), got {x_grid}"

    assert_shape(z_tokens, [2, 64, cfg.model.embed_dim], "template_tokens")
    assert_shape(x_tokens, [2, 256, cfg.model.embed_dim], "search_tokens")
    assert_shape(refined_search, [2, 256, cfg.model.embed_dim], "refined_search")
    assert_shape(backbone_out, [2, 256, cfg.model.embed_dim], "backbone_output")
    assert_shape(sa_out, [2, 256, cfg.model.embed_dim], "sa_assm_output")
    assert_shape(air_out, [2, 256, cfg.model.embed_dim], "air_output")

    assert len(h_list) == cfg.model.num_sasm_blocks
    for i, h in enumerate(h_list):
        assert_shape(h, [2, 256, cfg.model.hidden_dim], f"h_list[{i}]")

    assert_shape(aux["attn"], [2, 256, 256], "air_attn")
    assert_shape(aux["global_context"], [2, 256, cfg.model.embed_dim], "air_global_context")

    print("PASS: patch embed + TGSN + backbone + SA-ASSM + AIR integration")


def test_air_with_real_dataset_sample():
    """
    Optional real-data integration test.
    """
    print("\n=== test_air_with_real_dataset_sample ===")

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
    air = build_air_from_config(cfg)

    z_tokens, x_tokens, _, _ = patch_embed(template, search)
    refined_search, _ = tgsn(z_tokens, x_tokens, return_aux=True)
    backbone_out, _, _ = backbone(refined_search, h_prev_list=None, return_aux=True)
    sa_out, _ = sa_assm(backbone_out, return_aux=True)
    air_out, aux = air(sa_out, return_aux=True)

    print_tensor(z_tokens, "real_template_tokens")
    print_tensor(x_tokens, "real_search_tokens")
    print_tensor(refined_search, "real_refined_search")
    print_tensor(backbone_out, "real_backbone_output")
    print_tensor(sa_out, "real_sa_assm_output")
    print_tensor(air_out, "real_air_output")

    assert_shape(z_tokens, [1, 64, cfg.model.embed_dim], "real_template_tokens")
    assert_shape(x_tokens, [1, 256, cfg.model.embed_dim], "real_search_tokens")
    assert_shape(refined_search, [1, 256, cfg.model.embed_dim], "real_refined_search")
    assert_shape(backbone_out, [1, 256, cfg.model.embed_dim], "real_backbone_output")
    assert_shape(sa_out, [1, 256, cfg.model.embed_dim], "real_sa_assm_output")
    assert_shape(air_out, [1, 256, cfg.model.embed_dim], "real_air_output")

    assert_shape(aux["attn"], [1, 256, 256], "real_air_attn")

    print("PASS: AIR with real dataset sample")


if __name__ == "__main__":
    print("Running AIR tests...")

    test_air_basic_shapes()
    test_air_attention_row_sum()
    test_air_residual_behavior()
    test_air_without_gate()
    test_air_integration_pipeline()
    test_air_with_real_dataset_sample()

    print("\nAll AIR tests completed.")