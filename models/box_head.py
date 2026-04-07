# models/box_head.py

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    elif name == "relu":
        return nn.ReLU(inplace=True)
    elif name == "silu" or name == "swish":
        return nn.SiLU(inplace=True)
    elif name == "identity" or name == "none":
        return nn.Identity()
    else:
        raise ValueError(f"Unsupported activation: {name}")


class MLP(nn.Module):
    """
    Simple MLP for bbox regression / score prediction.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 3,
        act_layer: str = "gelu",
        drop: float = 0.0,
        out_activation: str | None = None,
    ) -> None:
        super().__init__()

        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        dims = [in_dim]
        if num_layers == 1:
            dims.append(out_dim)
        else:
            for _ in range(num_layers - 1):
                dims.append(hidden_dim)
            dims.append(out_dim)

        layers = []
        for i in range(len(dims) - 1):
            in_d = dims[i]
            out_d = dims[i + 1]
            is_last = (i == len(dims) - 2)

            layers.append(nn.Linear(in_d, out_d, bias=True))

            if not is_last:
                layers.append(build_activation(act_layer))
                if drop > 0:
                    layers.append(nn.Dropout(drop))
            else:
                if out_activation is not None:
                    out_activation = out_activation.lower()
                    if out_activation == "sigmoid":
                        layers.append(nn.Sigmoid())
                    elif out_activation == "tanh":
                        layers.append(nn.Tanh())
                    elif out_activation == "relu":
                        layers.append(nn.ReLU(inplace=True))
                    else:
                        raise ValueError(f"Unsupported out_activation: {out_activation}")

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BoxHead(nn.Module):
    """
    Tracking-aware box head for SMTrack-SAIR.

    Inputs:
        x: [B, N, C]  search tokens after AIR
        search_grid: optional (H, W)

    Outputs:
        pred_boxes : [B, 4] normalized cxcywh in [0,1]
        pred_scores: [B, 1] quality/objectness logits

    Main idea:
        1) Compute token-wise localization logits
        2) Add center prior to stabilize tracking
        3) Softmax over tokens to get token weights
        4) Aggregate token features using weighted-mean + max pooling
        5) Predict bbox + quality score from fused feature
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 3,
        act_layer: str = "gelu",
        drop: float = 0.0,
        center_prior_strength: float = 1.0,
        pooled_max_ratio: float = 0.5,
        score_sigmoid: bool = False,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {num_layers}")

        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.center_prior_strength = float(center_prior_strength)
        self.pooled_max_ratio = float(pooled_max_ratio)
        self.score_sigmoid = bool(score_sigmoid)

        self.norm = nn.LayerNorm(dim)

        # token-wise localization / importance logit
        self.token_score = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, 1, bias=True),
        )

        # learnable center prior scale
        self.center_bias = nn.Parameter(torch.tensor(1.0))

        # fused feature refinement
        self.global_proj = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim, bias=True),
        )

        # bbox head -> normalized cxcywh
        self.bbox_head = MLP(
            in_dim=dim,
            hidden_dim=hidden_dim,
            out_dim=4,
            num_layers=num_layers,
            act_layer=act_layer,
            drop=drop,
            out_activation="sigmoid",
        )

        # score head -> logits by default
        self.score_head = MLP(
            in_dim=dim,
            hidden_dim=hidden_dim,
            out_dim=1,
            num_layers=max(1, num_layers - 1),
            act_layer=act_layer,
            drop=drop,
            out_activation="sigmoid" if score_sigmoid else None,
        )

    def _infer_grid(self, num_tokens: int, search_grid: Optional[Tuple[int, int]]) -> Tuple[int, int]:
        if search_grid is not None:
            H, W = search_grid
            if H * W != num_tokens:
                raise ValueError(
                    f"search_grid mismatch: H*W={H*W}, num_tokens={num_tokens}"
                )
            return H, W

        side = int(math.sqrt(num_tokens))
        if side * side != num_tokens:
            raise ValueError(
                f"Cannot infer square grid from num_tokens={num_tokens}. "
                f"Please pass search_grid explicitly."
            )
        return side, side

    def build_center_prior(
        self,
        batch_size: int,
        num_tokens: int,
        device: torch.device,
        dtype: torch.dtype,
        search_grid: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Center prior encouraging tokens near search-center.

        Returns:
            prior: [B, N, 1]
        """
        H, W = self._infer_grid(num_tokens, search_grid)

        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, steps=H, device=device, dtype=dtype),
            torch.linspace(0.0, 1.0, steps=W, device=device, dtype=dtype),
            indexing="ij",
        )

        cx = 0.5
        cy = 0.5
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        sigma = 0.25
        prior = torch.exp(-dist2 / (2.0 * sigma * sigma))  # [H, W]
        prior = prior.reshape(1, H * W, 1).repeat(batch_size, 1, 1)  # [B, N, 1]
        return prior

    def weighted_pool(
        self,
        x: torch.Tensor,
        token_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x           : [B, N, C]
            token_logits: [B, N, 1]

        Returns:
            pooled        : [B, C]
            token_weights : [B, N, 1]
        """
        token_weights = F.softmax(token_logits, dim=1)
        pooled_mean = (x * token_weights).sum(dim=1)   # [B, C]
        pooled_max = x.max(dim=1).values               # [B, C]
        pooled = pooled_mean + self.pooled_max_ratio * pooled_max
        return pooled, token_weights

    def forward(
        self,
        x: torch.Tensor,
        search_grid: Optional[Tuple[int, int]] = None,
        return_aux: bool = False,
    ):
        """
        Args:
            x         : [B, N, C]
            search_grid: optional (H, W)
            return_aux: whether to return aux dict

        Returns:
            pred_boxes : [B, 4]
            pred_scores: [B, 1]
            aux        : optional dict
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be torch.Tensor, got {type(x)}")
        if x.dim() != 3:
            raise ValueError(f"x must be [B, N, C], got shape {list(x.shape)}")

        B, N, C = x.shape
        if C != self.dim:
            raise ValueError(
                f"Input channel mismatch: expected dim={self.dim}, got {C}"
            )

        x_norm = self.norm(x)  # [B, N, C]

        # token-level localization logits
        token_logits_raw = self.token_score(x_norm)  # [B, N, 1]

        # center prior
        center_prior = self.build_center_prior(
            batch_size=B,
            num_tokens=N,
            device=x.device,
            dtype=x.dtype,
            search_grid=search_grid,
        )  # [B, N, 1]

        token_logits = token_logits_raw + (
            self.center_prior_strength * self.center_bias * center_prior
        )

        pooled, token_weights = self.weighted_pool(x_norm, token_logits)
        pooled_refined = self.global_proj(pooled) + pooled

        pred_boxes = self.bbox_head(pooled_refined)   # [B,4], already sigmoid
        pred_scores = self.score_head(pooled_refined) # [B,1], logits by default

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "token_logits_raw": token_logits_raw,  # [B, N, 1]
                "center_prior": center_prior,          # [B, N, 1]
                "token_logits": token_logits,          # [B, N, 1]
                "token_weights": token_weights,        # [B, N, 1]
                "pooled": pooled,                      # [B, C]
                "pooled_refined": pooled_refined,      # [B, C]
            }
            return pred_boxes, pred_scores, aux

        return pred_boxes, pred_scores

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, hidden_dim={self.hidden_dim}, "
            f"num_layers={self.num_layers}, center_prior_strength={self.center_prior_strength}, "
            f"pooled_max_ratio={self.pooled_max_ratio}, score_sigmoid={self.score_sigmoid}"
        )


def build_box_head_from_config(cfg) -> BoxHead:
    return BoxHead(
        dim=cfg.model.embed_dim,
        hidden_dim=cfg.model.bbox_head_dim,
        num_layers=cfg.model.bbox_head_layers,
        act_layer=cfg.model.act_layer,
        drop=cfg.model.drop_rate,
        center_prior_strength=getattr(cfg.model, "center_prior_strength", 1.0),
        pooled_max_ratio=getattr(cfg.model, "pooled_max_ratio", 0.5),
        score_sigmoid=False,  # keep logits for BCEWithLogitsLoss
    )


if __name__ == "__main__":
    import os
    import sys

    ROOT = os.path.dirname(os.path.dirname(__file__))
    if ROOT not in sys.path:
        sys.path.append(ROOT)

    from configs.default import get_config

    cfg = get_config()
    model = build_box_head_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)

    pred_boxes, pred_scores, aux = model(x, search_grid=(16, 16), return_aux=True)

    print("=== BoxHead Test ===")
    print("input x           :", x.shape)
    print("pred_boxes        :", pred_boxes.shape)
    print("pred_scores       :", pred_scores.shape)
    print("token_logits_raw  :", aux["token_logits_raw"].shape)
    print("center_prior      :", aux["center_prior"].shape)
    print("token_logits      :", aux["token_logits"].shape)
    print("token_weights     :", aux["token_weights"].shape)
    print("pooled            :", aux["pooled"].shape)
    print("pooled_refined    :", aux["pooled_refined"].shape)
    print("boxes min/max     :", pred_boxes.min().item(), pred_boxes.max().item())