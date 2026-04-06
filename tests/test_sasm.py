# tests/test_sasm.py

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
from models.sasm import SASM, build_sasm_from_config
from utils.dummy_input import get_dummy_template_search
from utils.shape_debug import assert_shape, print_tensor


def test_sasm_without_prev_state():
    cfg = get_config()
    model = build_sasm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)

    y, h_next, aux = model(x, h_prev=None, return_aux=True)

    print("\n=== test_sasm_without_prev_state ===")
    print_tensor(x, "input_tokens")
    print_tensor(y, "output_tokens")
    print_tensor(h_next, "hidden_state")

    assert_shape(x, [2, 256, cfg.model.embed_dim], "input_tokens")
    assert_shape(y, [2, 256, cfg.model.embed_dim], "output_tokens")
    assert_shape(h_next, [2, 256, cfg.model.hidden_dim], "hidden_state")

    assert_shape(aux["candidate"], [2, 256, cfg.model.hidden_dim], "candidate")
    assert_shape(aux["input_gate"], [2, 256, cfg.model.hidden_dim], "input_gate")
    assert_shape(aux["forget_gate"], [2, 256, cfg.model.hidden_dim], "forget_gate")
    assert_shape(aux["prev_state_mod"], [2, 256, cfg.model.hidden_dim], "prev_state_mod")
    assert_shape(aux["update"], [2, 256, cfg.model.embed_dim], "update")

    print("PASS: SASM without previous state")


def test_sasm_with_prev_state():
    cfg = get_config()
    model = build_sasm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    h_prev = torch.randn(2, 256, cfg.model.hidden_dim)

    y, h_next, aux = model(x, h_prev=h_prev, return_aux=True)

    print("\n=== test_sasm_with_prev_state ===")
    print_tensor(x, "input_tokens")
    print_tensor(h_prev, "prev_hidden_state")
    print_tensor(y, "output_tokens")
    print_tensor(h_next, "next_hidden_state")

    assert_shape(y, [2, 256, cfg.model.embed_dim], "output_tokens")
    assert_shape(h_next, [2, 256, cfg.model.hidden_dim], "next_hidden_state")

    # hidden state should generally change
    diff = (h_next - h_prev).abs().mean().item()
    print("mean |h_next - h_prev|:", diff)
    assert diff > 0.0, "Hidden state should change when previous state is provided"

    print("PASS: SASM with previous state")


def test_sasm_gate_range():
    cfg = get_config()
    model = build_sasm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    _, _, aux = model(x, h_prev=None, return_aux=True)

    input_gate = aux["input_gate"]
    forget_gate = aux["forget_gate"]

    print("\n=== test_sasm_gate_range ===")
    print("input_gate min/max :", input_gate.min().item(), input_gate.max().item())
    print("forget_gate min/max:", forget_gate.min().item(), forget_gate.max().item())

    assert input_gate.min().item() >= 0.0 and input_gate.max().item() <= 1.0, \
        "input_gate should be in [0, 1]"
    assert forget_gate.min().item() >= 0.0 and forget_gate.max().item() <= 1.0, \
        "forget_gate should be in [0, 1]"

    print("PASS: gate range check")


def test_sasm_init_state():
    cfg = get_config()
    model = build_sasm_from_config(cfg)

    h0 = model.init_state(
        batch_size=2,
        num_tokens=256,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    print("\n=== test_sasm_init_state ===")
    print_tensor(h0, "init_state")

    assert_shape(h0, [2, 256, cfg.model.hidden_dim], "init_state")
    assert torch.allclose(h0, torch.zeros_like(h0)), "Initial state should be all zeros"

    print("PASS: init_state")


def test_sasm_residual_behavior():
    cfg = get_config()
    model = build_sasm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)
    y, _, aux = model(x, h_prev=None, return_aux=True)

    print("\n=== test_sasm_residual_behavior ===")
    print("gamma:", aux["gamma"].item())

    diff = (y - x).abs().mean().item()
    print("mean |y - x|:", diff)

    assert diff > 0.0, "Residual output should differ from input when gamma=1"

    print("PASS: residual behavior")


def test_sasm_temporal_step_consistency():
    cfg = get_config()
    model = build_sasm_from_config(cfg)

    x1 = torch.randn(2, 256, cfg.model.embed_dim)
    x2 = torch.randn(2, 256, cfg.model.embed_dim)

    y1, h1, _ = model(x1, h_prev=None, return_aux=True)
    y2, h2, _ = model(x2, h_prev=h1, return_aux=True)

    print("\n=== test_sasm_temporal_step_consistency ===")
    print_tensor(y1, "y_step1")
    print_tensor(h1, "h_step1")
    print_tensor(y2, "y_step2")
    print_tensor(h2, "h_step2")

    assert_shape(y1, [2, 256, cfg.model.embed_dim], "y_step1")
    assert_shape(h1, [2, 256, cfg.model.hidden_dim], "h_step1")
    assert_shape(y2, [2, 256, cfg.model.embed_dim], "y_step2")
    assert_shape(h2, [2, 256, cfg.model.hidden_dim], "h_step2")

    diff = (h2 - h1).abs().mean().item()
    print("mean |h2 - h1|:", diff)
    assert diff > 0.0, "State should evolve across temporal steps"

    print("PASS: temporal step consistency")


def test_sasm_patch_tgsn_integration():
    cfg = get_config()

    patch_embed = build_patch_embed_from_config(cfg)
    tgsn = build_tgsn_from_config(cfg)
    sasm = build_sasm_from_config(cfg)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        channels=cfg.model.in_chans,
    )

    z_tokens, x_tokens, _, _ = patch_embed(template, search)
    refined_search, _ = tgsn(z_tokens, x_tokens, return_aux=True)
    y, h_next, aux = sasm(refined_search, h_prev=None, return_aux=True)

    print("\n=== test_sasm_patch_tgsn_integration ===")
    print_tensor(z_tokens, "template_tokens")
    print_tensor(x_tokens, "search_tokens")
    print_tensor(refined_search, "refined_search")
    print_tensor(y, "sasm_output")
    print_tensor(h_next, "sasm_hidden")

    assert_shape(z_tokens, [2, 64, cfg.model.embed_dim], "template_tokens")
    assert_shape(refined_search, [2, 256, cfg.model.embed_dim], "refined_search")
    assert_shape(y, [2, 256, cfg.model.embed_dim], "sasm_output")
    assert_shape(h_next, [2, 256, cfg.model.hidden_dim], "sasm_hidden")
    assert_shape(aux["input_gate"], [2, 256, cfg.model.hidden_dim], "input_gate")

    print("PASS: patch embed + TGSN + SASM integration")


def test_sasm_with_real_dataset_sample():
    """
    Optional real-data integration test.
    """
    print("\n=== test_sasm_with_real_dataset_sample ===")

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
    sasm = build_sasm_from_config(cfg)

    z_tokens, x_tokens, _, _ = patch_embed(template, search)
    refined_search, _ = tgsn(z_tokens, x_tokens, return_aux=True)
    y, h_next, _ = sasm(refined_search, h_prev=None, return_aux=True)

    print_tensor(z_tokens, "real_template_tokens")
    print_tensor(x_tokens, "real_search_tokens")
    print_tensor(refined_search, "real_refined_search")
    print_tensor(y, "real_sasm_output")
    print_tensor(h_next, "real_sasm_hidden")

    assert_shape(z_tokens, [1, 64, cfg.model.embed_dim], "real_template_tokens")
    assert_shape(x_tokens, [1, 256, cfg.model.embed_dim], "real_search_tokens")
    assert_shape(y, [1, 256, cfg.model.embed_dim], "real_sasm_output")
    assert_shape(h_next, [1, 256, cfg.model.hidden_dim], "real_sasm_hidden")

    print("PASS: SASM with real dataset sample")


if __name__ == "__main__":
    print("Running SASM tests...")

    test_sasm_without_prev_state()
    test_sasm_with_prev_state()
    test_sasm_gate_range()
    test_sasm_init_state()
    test_sasm_residual_behavior()
    test_sasm_temporal_step_consistency()
    test_sasm_patch_tgsn_integration()
    test_sasm_with_real_dataset_sample()

    print("\nAll SASM tests completed.")