from typing import Dict, Tuple

import torch
import torch.nn as nn


class ConvHeadBranch(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, out_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BoxHead(nn.Module):
    """
    OSTrack-style 3-branch head:
    - cls_map:  [B, 1, Hp, Wp]
    - off_map:  [B, 2, Hp, Wp]
    - size_map: [B, 2, Hp, Wp]

    Extra outputs:
    - score_map : alias of cls_map
    - score_peak: [B, 1]
    - score_mean: [B, 1]
    """

    def __init__(self, dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.cls_branch = ConvHeadBranch(dim, 1, hidden_dim=hidden_dim)
        self.off_branch = ConvHeadBranch(dim, 2, hidden_dim=hidden_dim)
        self.size_branch = ConvHeadBranch(dim, 2, hidden_dim=hidden_dim)

    def _compute_score_stats(self, score_map: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = score_map.shape[0]
        flat = score_map.view(b, -1)
        score_peak = flat.max(dim=1, keepdim=True)[0]
        score_mean = flat.mean(dim=1, keepdim=True)
        return {
            "score_peak": score_peak,
            "score_mean": score_mean,
        }

    def forward(self, feat_tokens: torch.Tensor, hw: Tuple[int, int]) -> Dict[str, torch.Tensor]:
        b, l, d = feat_tokens.shape
        hp, wp = hw

        if l != hp * wp:
            raise ValueError(f"Token length mismatch: L={l}, hw=({hp},{wp}), hp*wp={hp*wp}")

        x = feat_tokens.transpose(1, 2).reshape(b, d, hp, wp)

        cls_map = torch.sigmoid(self.cls_branch(x))
        off_map = torch.sigmoid(self.off_branch(x))
        size_map = torch.sigmoid(self.size_branch(x))

        score_map = cls_map
        score_stats = self._compute_score_stats(score_map)

        return {
            "cls_map": cls_map,
            "off_map": off_map,
            "size_map": size_map,
            "score_map": score_map,
            "score_peak": score_stats["score_peak"],
            "score_mean": score_stats["score_mean"],
        }


if __name__ == "__main__":
    m = BoxHead(dim=384)
    x = torch.randn(2, 256, 384)
    out = m(x, (16, 16))
    print("[box_head.py] cls_map:", out["cls_map"].shape)
    print("[box_head.py] off_map:", out["off_map"].shape)
    print("[box_head.py] size_map:", out["size_map"].shape)
    print("[box_head.py] score_map:", out["score_map"].shape)
    print("[box_head.py] score_peak:", out["score_peak"].shape)
    print("[box_head.py] score_mean:", out["score_mean"].shape)