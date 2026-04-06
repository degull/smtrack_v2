# models/patch_embed.py
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    """
    2D Image to Patch Embedding

    Input:
        x: [B, C, H, W]

    Output:
        tokens: [B, N, embed_dim]
        grid_size: (Hp, Wp)
    """

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 256,
        norm_layer: Optional[nn.Module] = nn.LayerNorm,
        flatten: bool = True,
    ) -> None:
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.flatten = flatten

        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
            bias=True,
        )

        self.norm = norm_layer(embed_dim) if norm_layer is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Args:
            x: [B, C, H, W]

        Returns:
            tokens: [B, N, C] if flatten=True
                    [B, C, Hp, Wp] if flatten=False
            grid_size: (Hp, Wp)
        """
        if x.dim() != 4:
            raise ValueError(f"PatchEmbed expects 4D input [B, C, H, W], got shape {x.shape}")

        B, C, H, W = x.shape

        if C != self.in_chans:
            raise ValueError(
                f"Input channel mismatch: expected {self.in_chans}, got {C}"
            )

        if H % self.patch_size != 0 or W % self.patch_size != 0:
            raise ValueError(
                f"Input size ({H}, {W}) must be divisible by patch_size={self.patch_size}"
            )

        x = self.proj(x)  # [B, embed_dim, Hp, Wp]
        Hp, Wp = x.shape[2], x.shape[3]

        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # [B, N, C]
            x = self.norm(x)
        else:
            # optional path: normalize channel-last then restore
            x = x.permute(0, 2, 3, 1)         # [B, Hp, Wp, C]
            x = self.norm(x)
            x = x.permute(0, 3, 1, 2)         # [B, C, Hp, Wp]

        return x, (Hp, Wp)

    def extra_repr(self) -> str:
        return (
            f"img_size={self.img_size}, patch_size={self.patch_size}, "
            f"in_chans={self.in_chans}, embed_dim={self.embed_dim}, "
            f"num_patches={self.num_patches}"
        )


class DualPatchEmbed(nn.Module):
    """
    Separate patch embedding for template and search images.

    Template input:
        z: [B, C, Ht, Wt]
    Search input:
        x: [B, C, Hs, Ws]

    Output:
        z_tokens: [B, Nz, C]
        x_tokens: [B, Nx, C]
        z_grid: (Hzp, Wzp)
        x_grid: (Hxp, Wxp)
    """

    def __init__(
        self,
        template_size: int = 128,
        search_size: int = 256,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 256,
        norm_layer: Optional[nn.Module] = nn.LayerNorm,
        flatten: bool = True,
        share_proj: bool = True,
    ) -> None:
        super().__init__()

        self.template_size = template_size
        self.search_size = search_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.flatten = flatten
        self.share_proj = share_proj

        self.template_embed = PatchEmbed(
            img_size=template_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer,
            flatten=flatten,
        )

        if share_proj:
            self.search_embed = self.template_embed
        else:
            self.search_embed = PatchEmbed(
                img_size=search_size,
                patch_size=patch_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
                norm_layer=norm_layer,
                flatten=flatten,
            )

    def forward(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int], Tuple[int, int]]:
        """
        Args:
            template: [B, C, Ht, Wt]
            search:   [B, C, Hs, Ws]

        Returns:
            template_tokens: [B, Nt, C]
            search_tokens:   [B, Ns, C]
            template_grid:   (Htp, Wtp)
            search_grid:     (Hsp, Wsp)
        """
        template_tokens, template_grid = self.template_embed(template)
        search_tokens, search_grid = self.search_embed(search)

        return template_tokens, search_tokens, template_grid, search_grid


def build_patch_embed_from_config(cfg):
    """
    Build DualPatchEmbed from config object.
    """
    norm_layer = nn.LayerNorm if cfg.model.norm_layer.lower() == "layernorm" else nn.LayerNorm

    return DualPatchEmbed(
        template_size=cfg.model.template_size,
        search_size=cfg.model.search_size,
        patch_size=cfg.model.patch_size,
        in_chans=cfg.model.in_chans,
        embed_dim=cfg.model.embed_dim,
        norm_layer=norm_layer,
        flatten=True,
        share_proj=True,
    )


if __name__ == "__main__":
    from configs.default import get_config

    cfg = get_config()
    model = build_patch_embed_from_config(cfg)

    template = torch.randn(2, 3, cfg.model.template_size, cfg.model.template_size)
    search = torch.randn(2, 3, cfg.model.search_size, cfg.model.search_size)

    z_tokens, x_tokens, z_grid, x_grid = model(template, search)

    print("Template tokens shape :", z_tokens.shape)
    print("Search tokens shape   :", x_tokens.shape)
    print("Template grid         :", z_grid)
    print("Search grid           :", x_grid)

    # expected:
    # template_size=128, patch_size=16 -> 8x8 = 64 tokens
    # search_size=256, patch_size=16 -> 16x16 = 256 tokens