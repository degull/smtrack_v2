# tests/test_full_model.py

from __future__ import annotations

import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import torch

from configs.default import get_config
from models.smtrack_sair import build_smtrack_sair_from_config
from utils.dummy_input import get_dummy_template_search
from utils.shape_debug import assert_shape, print_tensor


def test_full_model_forward_dummy():
    cfg = get_config()
    model = build_smtrack_sair_from_config(cfg)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        channels=cfg.model.in_chans,
    )

    out = model(template, search, h_prev_list=None, return_aux=True)

    print("\n=== test_full_model_forward_dummy ===")
    print_tensor(template, "template_input")
    print_tensor(search, "search_input")
    print_tensor(out["template_tokens"], "template_tokens")
    print_tensor(out["search_tokens"], "search_tokens")
    print_tensor(out["backbone_out"], "backbone_out")
    print_tensor(out["pred_boxes"], "pred_boxes")
    print_tensor(out["pred_scores"], "pred_scores")

    assert_shape(template, [2, 3, cfg.model.template_size, cfg.model.template_size], "template_input")
    assert_shape(search, [2, 3, cfg.model.search_size, cfg.model.search_size], "search_input")

    assert_shape(out["template_tokens"], [2, 64, cfg.model.embed_dim], "template_tokens")
    assert_shape(out["search_tokens"], [2, 256, cfg.model.embed_dim], "search_tokens")
    assert_shape(out["search_tokens_refined"], [2, 256, cfg.model.embed_dim], "search_tokens_refined")
    assert_shape(out["backbone_out"], [2, 256, cfg.model.embed_dim], "backbone_out")
    assert_shape(out["sa_assm_out"], [2, 256, cfg.model.embed_dim], "sa_assm_out")
    assert_shape(out["air_out"], [2, 256, cfg.model.embed_dim], "air_out")
    assert_shape(out["pred_boxes"], [2, 4], "pred_boxes")
    assert_shape(out["pred_scores"], [2, 1], "pred_scores")

    assert out["template_grid"] == (8, 8), f"Expected template grid (8, 8), got {out['template_grid']}"
    assert out["search_grid"] == (16, 16), f"Expected search grid (16, 16), got {out['search_grid']}"

    assert len(out["h_next_list"]) == cfg.model.num_sasm_blocks
    for i, h in enumerate(out["h_next_list"]):
        assert_shape(h, [2, 256, cfg.model.hidden_dim], f"h_next_list[{i}]")

    print("PASS: full model forward with dummy input")


def test_full_model_hidden_state_reuse():
    cfg = get_config()
    model = build_smtrack_sair_from_config(cfg)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        channels=cfg.model.in_chans,
    )

    out1 = model(template, search, h_prev_list=None, return_aux=True)
    out2 = model(template, search, h_prev_list=out1["h_next_list"], return_aux=True)

    print("\n=== test_full_model_hidden_state_reuse ===")
    print_tensor(out1["pred_boxes"], "pred_boxes_step1")
    print_tensor(out2["pred_boxes"], "pred_boxes_step2")

    assert_shape(out1["pred_boxes"], [2, 4], "pred_boxes_step1")
    assert_shape(out2["pred_boxes"], [2, 4], "pred_boxes_step2")
    assert_shape(out1["pred_scores"], [2, 1], "pred_scores_step1")
    assert_shape(out2["pred_scores"], [2, 1], "pred_scores_step2")

    diffs = []
    for h1, h2 in zip(out1["h_next_list"], out2["h_next_list"]):
        diffs.append((h2 - h1).abs().mean().item())

    print("mean |h_step2 - h_step1| per block:", diffs)
    assert any(d > 0.0 for d in diffs), "Hidden states should evolve when reused"

    print("PASS: hidden state reuse")


def test_full_model_output_range():
    cfg = get_config()
    model = build_smtrack_sair_from_config(cfg)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        channels=cfg.model.in_chans,
    )

    out = model(template, search, h_prev_list=None, return_aux=True)

    print("\n=== test_full_model_output_range ===")
    print("pred_boxes min:", out["pred_boxes"].min().item())
    print("pred_boxes max:", out["pred_boxes"].max().item())

    assert out["pred_boxes"].min().item() >= 0.0, "pred_boxes must be >= 0"
    assert out["pred_boxes"].max().item() <= 1.0, "pred_boxes must be <= 1"

    print("PASS: full model bbox output range")


def test_full_model_ablation_no_tgsn():
    cfg = get_config()
    cfg2 = copy.deepcopy(cfg)
    cfg2.model.use_tgsn = False

    model = build_smtrack_sair_from_config(cfg2)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg2.model.template_size,
        search_size=cfg2.model.search_size,
        channels=cfg2.model.in_chans,
    )

    out = model(template, search, h_prev_list=None, return_aux=True)

    print("\n=== test_full_model_ablation_no_tgsn ===")
    print_tensor(out["pred_boxes"], "pred_boxes_no_tgsn")
    print_tensor(out["pred_scores"], "pred_scores_no_tgsn")

    assert_shape(out["pred_boxes"], [2, 4], "pred_boxes_no_tgsn")
    assert_shape(out["pred_scores"], [2, 1], "pred_scores_no_tgsn")

    print("PASS: ablation without TGSN")


def test_full_model_ablation_no_sa_assm():
    cfg = get_config()
    cfg2 = copy.deepcopy(cfg)
    cfg2.model.use_sa_assm = False

    model = build_smtrack_sair_from_config(cfg2)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg2.model.template_size,
        search_size=cfg2.model.search_size,
        channels=cfg2.model.in_chans,
    )

    out = model(template, search, h_prev_list=None, return_aux=True)

    print("\n=== test_full_model_ablation_no_sa_assm ===")
    print_tensor(out["pred_boxes"], "pred_boxes_no_sa_assm")
    print_tensor(out["pred_scores"], "pred_scores_no_sa_assm")

    assert_shape(out["pred_boxes"], [2, 4], "pred_boxes_no_sa_assm")
    assert_shape(out["pred_scores"], [2, 1], "pred_scores_no_sa_assm")

    print("PASS: ablation without SA-ASSM")


def test_full_model_ablation_no_air():
    cfg = get_config()
    cfg2 = copy.deepcopy(cfg)
    cfg2.model.use_air = False

    model = build_smtrack_sair_from_config(cfg2)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg2.model.template_size,
        search_size=cfg2.model.search_size,
        channels=cfg2.model.in_chans,
    )

    out = model(template, search, h_prev_list=None, return_aux=True)

    print("\n=== test_full_model_ablation_no_air ===")
    print_tensor(out["pred_boxes"], "pred_boxes_no_air")
    print_tensor(out["pred_scores"], "pred_scores_no_air")

    assert_shape(out["pred_boxes"], [2, 4], "pred_boxes_no_air")
    assert_shape(out["pred_scores"], [2, 1], "pred_scores_no_air")

    print("PASS: ablation without AIR")


def test_full_model_real_dataset_sample():
    """
    Optional real-data integration test.
    """
    print("\n=== test_full_model_real_dataset_sample ===")

    try:
        from datasets.tracking_dataset import GOT10KTrackingDataset
    except Exception as e:
        print(f"SKIP: cannot import dataset module: {e}")
        return

    cfg = get_config()
    model = build_smtrack_sair_from_config(cfg)

    try:
        dataset = GOT10KTrackingDataset(cfg, split="train", transform=None, normalize=True)
        sample = dataset[0]
    except Exception as e:
        print(f"SKIP: cannot load dataset sample: {e}")
        return

    template = sample["template"].unsqueeze(0)
    search = sample["search"].unsqueeze(0)

    out = model(template, search, h_prev_list=None, return_aux=True)

    print_tensor(template, "real_template_input")
    print_tensor(search, "real_search_input")
    print_tensor(out["pred_boxes"], "real_pred_boxes")
    print_tensor(out["pred_scores"], "real_pred_scores")

    assert_shape(template, [1, 3, cfg.model.template_size, cfg.model.template_size], "real_template_input")
    assert_shape(search, [1, 3, cfg.model.search_size, cfg.model.search_size], "real_search_input")
    assert_shape(out["pred_boxes"], [1, 4], "real_pred_boxes")
    assert_shape(out["pred_scores"], [1, 1], "real_pred_scores")

    assert len(out["h_next_list"]) == cfg.model.num_sasm_blocks
    for i, h in enumerate(out["h_next_list"]):
        assert_shape(h, [1, 256, cfg.model.hidden_dim], f"real_h_next_list[{i}]")

    print("PASS: full model with real dataset sample")


if __name__ == "__main__":
    print("Running full model tests...")

    test_full_model_forward_dummy()
    test_full_model_hidden_state_reuse()
    test_full_model_output_range()
    test_full_model_ablation_no_tgsn()
    test_full_model_ablation_no_sa_assm()
    test_full_model_ablation_no_air()
    test_full_model_real_dataset_sample()

    print("\nAll full model tests completed.")