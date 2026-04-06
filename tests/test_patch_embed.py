# tests/test_patch_embed.py

from __future__ import annotations

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch

from configs.default import get_config
from models.patch_embed import PatchEmbed, DualPatchEmbed, build_patch_embed_from_config
from utils.dummy_input import get_dummy_template_search
from utils.shape_debug import print_tensor, assert_shape


def test_single_patch_embed_template():
    cfg = get_config()

    model = PatchEmbed(
        img_size=cfg.model.template_size,
        patch_size=cfg.model.patch_size,
        in_chans=cfg.model.in_chans,
        embed_dim=cfg.model.embed_dim,
        norm_layer=cfg.model.norm_layer,
        flatten=True,
    )

    template = torch.randn(
        2, cfg.model.in_chans, cfg.model.template_size, cfg.model.template_size
    )

    tokens, grid = model(template)

    print("\n=== test_single_patch_embed_template ===")
    print_tensor(tokens, "template_tokens")

    assert_shape(tokens, [2, 64, cfg.model.embed_dim], "template_tokens")
    assert grid == (8, 8), f"Expected template grid (8, 8), got {grid}"

    print("PASS: template patch embedding")


def test_single_patch_embed_search():
    cfg = get_config()

    model = PatchEmbed(
        img_size=cfg.model.search_size,
        patch_size=cfg.model.patch_size,
        in_chans=cfg.model.in_chans,
        embed_dim=cfg.model.embed_dim,
        norm_layer=cfg.model.norm_layer,
        flatten=True,
    )

    search = torch.randn(
        2, cfg.model.in_chans, cfg.model.search_size, cfg.model.search_size
    )

    tokens, grid = model(search)

    print("\n=== test_single_patch_embed_search ===")
    print_tensor(tokens, "search_tokens")

    assert_shape(tokens, [2, 256, cfg.model.embed_dim], "search_tokens")
    assert grid == (16, 16), f"Expected search grid (16, 16), got {grid}"

    print("PASS: search patch embedding")


def test_dual_patch_embed_dummy_input():
    cfg = get_config()

    model = build_patch_embed_from_config(cfg)

    template, search = get_dummy_template_search(
        batch_size=2,
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        channels=cfg.model.in_chans,
    )

    z_tokens, x_tokens, z_grid, x_grid = model(template, search)

    print("\n=== test_dual_patch_embed_dummy_input ===")
    print_tensor(z_tokens, "template_tokens")
    print_tensor(x_tokens, "search_tokens")

    assert_shape(z_tokens, [2, 64, cfg.model.embed_dim], "template_tokens")
    assert_shape(x_tokens, [2, 256, cfg.model.embed_dim], "search_tokens")

    assert z_grid == (8, 8), f"Expected template grid (8, 8), got {z_grid}"
    assert x_grid == (16, 16), f"Expected search grid (16, 16), got {x_grid}"

    print("PASS: dual patch embedding with dummy input")


def test_template_search_are_separated():
    cfg = get_config()

    model = build_patch_embed_from_config(cfg)

    template = torch.randn(
        2, cfg.model.in_chans, cfg.model.template_size, cfg.model.template_size
    )
    search = torch.randn(
        2, cfg.model.in_chans, cfg.model.search_size, cfg.model.search_size
    )

    z_tokens, x_tokens, _, _ = model(template, search)

    print("\n=== test_template_search_are_separated ===")
    print(f"template token count: {z_tokens.shape[1]}")
    print(f"search token count  : {x_tokens.shape[1]}")

    assert z_tokens.shape[1] != x_tokens.shape[1], (
        "Template and search token counts should be different"
    )
    assert z_tokens.shape[1] == 64, f"Expected 64 template tokens, got {z_tokens.shape[1]}"
    assert x_tokens.shape[1] == 256, f"Expected 256 search tokens, got {x_tokens.shape[1]}"

    print("PASS: template/search token separation")


def test_shared_projection_setting():
    cfg = get_config()

    model = DualPatchEmbed(
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        patch_size=cfg.model.patch_size,
        in_chans=cfg.model.in_chans,
        embed_dim=cfg.model.embed_dim,
        norm_layer=cfg.model.norm_layer,
        flatten=True,
        share_proj=True,
    )

    print("\n=== test_shared_projection_setting ===")
    print("share_proj:", model.share_proj)

    assert model.template_embed is model.search_embed, (
        "When share_proj=True, template_embed and search_embed should be the same module"
    )

    print("PASS: shared projection enabled")


def test_with_real_dataset_sample():
    """
    Optional test using actual GOT-10K dataset sample.
    If dataset loading fails for any reason, this test reports and skips.
    """
    print("\n=== test_with_real_dataset_sample ===")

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

    model = build_patch_embed_from_config(cfg)
    z_tokens, x_tokens, z_grid, x_grid = model(template, search)

    print_tensor(template, "real_template_input")
    print_tensor(search, "real_search_input")
    print_tensor(z_tokens, "real_template_tokens")
    print_tensor(x_tokens, "real_search_tokens")

    assert_shape(template, [1, 3, cfg.model.template_size, cfg.model.template_size], "real_template_input")
    assert_shape(search, [1, 3, cfg.model.search_size, cfg.model.search_size], "real_search_input")
    assert_shape(z_tokens, [1, 64, cfg.model.embed_dim], "real_template_tokens")
    assert_shape(x_tokens, [1, 256, cfg.model.embed_dim], "real_search_tokens")

    assert z_grid == (8, 8), f"Expected template grid (8, 8), got {z_grid}"
    assert x_grid == (16, 16), f"Expected search grid (16, 16), got {x_grid}"

    print("PASS: patch embedding with real dataset sample")


if __name__ == "__main__":
    print("Running patch embed tests...")

    test_single_patch_embed_template()
    test_single_patch_embed_search()
    test_dual_patch_embed_dummy_input()
    test_template_search_are_separated()
    test_shared_projection_setting()
    test_with_real_dataset_sample()

    print("\nAll patch embed tests completed.")