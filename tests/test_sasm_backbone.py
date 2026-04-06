# tests/test_sasm_backbone.py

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
from models.sasm_backbone import SASMBackbone, build_sasm_backbone_from_config
from utils.dummy_input import get_dummy_template_search
from utils.shape_debug import assert_shape, print_tensor


def test_backbone_without_prev_states():
    cfg = get_config()
    model = build_sasm_backbone_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)

    y, h_next_list, aux = model(x, h_prev_list=None, return_aux=True)

    print("\n=== test_backbone_without_prev_states ===")
    print_tensor(x, "input_tokens")
    print_tensor(y, "output_tokens")

    assert_shape(x, [2, 256, cfg.model.embed_dim], "input_tokens")
    assert_shape(y, [2, 256, cfg.model.embed_dim], "output_tokens")

    assert len(h_next_list) == cfg.model.num_sasm_blocks, \
        f"Expected {cfg.model.num_sasm_blocks} hidden states, got {len(h_next_list)}"

    for i, h in enumerate(h_next_list):
        assert_shape(h, [2, 256, cfg.model.hidden_dim], f"h_next_list[{i}]")

    assert len(aux["block_outputs"]) == cfg.model.num_sasm_blocks, \
        f"Expected {cfg.model.num_sasm_blocks} block outputs, got {len(aux['block_outputs'])}"

    for i, block_out in enumerate(aux["block_outputs"]):
        assert_shape(block_out, [2, 256, cfg.model.embed_dim], f"block_outputs[{i}]")

    assert len(aux["block_aux_list"]) == cfg.model.num_sasm_blocks, \
        f"Expected {cfg.model.num_sasm_blocks} block aux entries, got {len(aux['block_aux_list'])}"

    print("PASS: backbone without previous states")


def test_backbone_with_prev_states():
    cfg = get_config()
    model = build_sasm_backbone_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)

    y1, h1_list, _ = model(x, h_prev_list=None, return_aux=True)
    y2, h2_list, _ = model(x, h_prev_list=h1_list, return_aux=True)

    print("\n=== test_backbone_with_prev_states ===")
    print_tensor(y1, "output_step1")
    print_tensor(y2, "output_step2")

    assert_shape(y1, [2, 256, cfg.model.embed_dim], "output_step1")
    assert_shape(y2, [2, 256, cfg.model.embed_dim], "output_step2")

    assert len(h1_list) == cfg.model.num_sasm_blocks
    assert len(h2_list) == cfg.model.num_sasm_blocks

    diffs = []
    for i, (h1, h2) in enumerate(zip(h1_list, h2_list)):
        assert_shape(h1, [2, 256, cfg.model.hidden_dim], f"h1_list[{i}]")
        assert_shape(h2, [2, 256, cfg.model.hidden_dim], f"h2_list[{i}]")
        diff = (h2 - h1).abs().mean().item()
        diffs.append(diff)

    print("mean |h2 - h1| per block:", diffs)
    assert any(d > 0.0 for d in diffs), "At least one block state should change across steps"

    print("PASS: backbone with previous states")


def test_backbone_init_state_list():
    cfg = get_config()
    model = build_sasm_backbone_from_config(cfg)

    h0_list = model.init_state_list(
        batch_size=2,
        num_tokens=256,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    print("\n=== test_backbone_init_state_list ===")
    print("num init states:", len(h0_list))

    assert len(h0_list) == cfg.model.num_sasm_blocks, \
        f"Expected {cfg.model.num_sasm_blocks} init states, got {len(h0_list)}"

    for i, h in enumerate(h0_list):
        print_tensor(h, f"init_state[{i}]")
        assert_shape(h, [2, 256, cfg.model.hidden_dim], f"init_state[{i}]")
        assert torch.allclose(h, torch.zeros_like(h)), f"init_state[{i}] should be all zeros"

    print("PASS: init_state_list")


def test_backbone_block_output_flow():
    cfg = get_config()
    model = build_sasm_backbone_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    y, h_list, aux = model(x, h_prev_list=None, return_aux=True)

    print("\n=== test_backbone_block_output_flow ===")
    block_outputs = aux["block_outputs"]

    assert len(block_outputs) == cfg.model.num_sasm_blocks

    for i, block_out in enumerate(block_outputs):
        print_tensor(block_out, f"block_output[{i}]")
        assert_shape(block_out, [2, 256, cfg.model.embed_dim], f"block_output[{i}]")

    # Final block output before out_norm should still match token shape
    assert_shape(block_outputs[-1], [2, 256, cfg.model.embed_dim], "final_block_output")
    assert_shape(y, [2, 256, cfg.model.embed_dim], "final_output")

    print("PASS: block output flow")


def test_backbone_custom_state_list():
    cfg = get_config()
    model = build_sasm_backbone_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    custom_h_prev_list = [
        torch.randn(2, 256, cfg.model.hidden_dim)
        for _ in range(cfg.model.num_sasm_blocks)
    ]

    y, h_next_list, _ = model(x, h_prev_list=custom_h_prev_list, return_aux=True)

    print("\n=== test_backbone_custom_state_list ===")
    print_tensor(y, "output_tokens")

    assert_shape(y, [2, 256, cfg.model.embed_dim], "output_tokens")
    assert len(h_next_list) == cfg.model.num_sasm_blocks

    for i, h in enumerate(h_next_list):
        assert_shape(h, [2, 256, cfg.model.hidden_dim], f"h_next_list[{i}]")

    print("PASS: custom previous state list")


def test_backbone_patch_tgsn_integration():
    cfg = get_config()

    patch_embed = build_patch_embed_from_config(cfg)
    tgsn = build_tgsn_from_config(cfg)
    backbone = build_sasm_backbone_from_config(cfg)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        channels=cfg.model.in_chans,
    )

    z_tokens, x_tokens, z_grid, x_grid = patch_embed(template, search)
    refined_search, _ = tgsn(z_tokens, x_tokens, return_aux=True)
    y, h_list, aux = backbone(refined_search, h_prev_list=None, return_aux=True)

    print("\n=== test_backbone_patch_tgsn_integration ===")
    print_tensor(z_tokens, "template_tokens")
    print_tensor(x_tokens, "search_tokens")
    print_tensor(refined_search, "refined_search")
    print_tensor(y, "backbone_output")

    assert z_grid == (8, 8), f"Expected template grid (8, 8), got {z_grid}"
    assert x_grid == (16, 16), f"Expected search grid (16, 16), got {x_grid}"

    assert_shape(z_tokens, [2, 64, cfg.model.embed_dim], "template_tokens")
    assert_shape(x_tokens, [2, 256, cfg.model.embed_dim], "search_tokens")
    assert_shape(refined_search, [2, 256, cfg.model.embed_dim], "refined_search")
    assert_shape(y, [2, 256, cfg.model.embed_dim], "backbone_output")

    assert len(h_list) == cfg.model.num_sasm_blocks
    for i, h in enumerate(h_list):
        assert_shape(h, [2, 256, cfg.model.hidden_dim], f"h_list[{i}]")

    assert len(aux["block_outputs"]) == cfg.model.num_sasm_blocks

    print("PASS: patch embed + TGSN + backbone integration")


def test_backbone_with_real_dataset_sample():
    """
    Optional real-data integration test.
    """
    print("\n=== test_backbone_with_real_dataset_sample ===")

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

    z_tokens, x_tokens, _, _ = patch_embed(template, search)
    refined_search, _ = tgsn(z_tokens, x_tokens, return_aux=True)
    y, h_list, _ = backbone(refined_search, h_prev_list=None, return_aux=True)

    print_tensor(z_tokens, "real_template_tokens")
    print_tensor(x_tokens, "real_search_tokens")
    print_tensor(refined_search, "real_refined_search")
    print_tensor(y, "real_backbone_output")

    assert_shape(z_tokens, [1, 64, cfg.model.embed_dim], "real_template_tokens")
    assert_shape(x_tokens, [1, 256, cfg.model.embed_dim], "real_search_tokens")
    assert_shape(refined_search, [1, 256, cfg.model.embed_dim], "real_refined_search")
    assert_shape(y, [1, 256, cfg.model.embed_dim], "real_backbone_output")

    assert len(h_list) == cfg.model.num_sasm_blocks
    for i, h in enumerate(h_list):
        assert_shape(h, [1, 256, cfg.model.hidden_dim], f"real_h_list[{i}]")

    print("PASS: backbone with real dataset sample")


if __name__ == "__main__":
    print("Running SASM backbone tests...")

    test_backbone_without_prev_states()
    test_backbone_with_prev_states()
    test_backbone_init_state_list()
    test_backbone_block_output_flow()
    test_backbone_custom_state_list()
    test_backbone_patch_tgsn_integration()
    test_backbone_with_real_dataset_sample()

    print("\nAll SASM backbone tests completed.")