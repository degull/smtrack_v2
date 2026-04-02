from typing import Tuple

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(
        self,
        in_chans: int = 3,
        embed_dim: int = 384,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        # x: [B, C, H, W]
        x = self.proj(x)  # [B, D, Hp, Wp]
        Hp, Wp = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)  # [B, L, D]
        return x, (Hp, Wp)


if __name__ == "__main__":
    m = PatchEmbed(in_chans=3, embed_dim=384, patch_size=16)
    x = torch.randn(2, 3, 256, 256)
    y, hw = m(x)
    print("[patch_embed.py] output shape:", y.shape)
    print("[patch_embed.py] patch grid:", hw)