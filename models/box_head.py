# models/box_head.py

from __future__ import annotations

from typing import Dict, Tuple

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
    Simple MLP used for bbox regression / score prediction.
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

        layers = []
        dims = [in_dim]

        if num_layers == 1:
            dims.append(out_dim)
        else:
            for _ in range(num_layers - 1):
                dims.append(hidden_dim)
            dims.append(out_dim)

        act = build_activation(act_layer)

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1], bias=True))

            is_last = (i == len(dims) - 2)
            if not is_last:
                layers.append(act)
                if drop > 0:
                    layers.append(nn.Dropout(drop))
            else:
                if out_activation is not None:
                    if out_activation.lower() == "sigmoid":
                        layers.append(nn.Sigmoid())
                    elif out_activation.lower() == "tanh":
                        layers.append(nn.Tanh())
                    elif out_activation.lower() == "relu":
                        layers.append(nn.ReLU(inplace=True))
                    else:
                        raise ValueError(f"Unsupported out_activation: {out_activation}")

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BoxHead(nn.Module):
    """
    Final bbox regression / classification head.

    Inputs:
        x: [B, N, C]  (search tokens after AIR)

    Outputs:
        pred_boxes:   [B, 4]  in normalized cxcywh format
        pred_scores:  [B, 1]  objectness / confidence
        aux: optional dict

    Main idea:
        1) Compute token score logits
        2) Convert logits to token weights
        3) Weighted token pooling -> scene/object feature
        4) Predict bbox + score from pooled feature

    Notes:
        - pred_boxes are normalized to [0,1] by sigmoid
        - pred_scores are objectness logits or sigmoid score depending on config
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 3,
        act_layer: str = "gelu",
        drop: float = 0.0,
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
        self.score_sigmoid = score_sigmoid

        self.norm = nn.LayerNorm(dim)

        # token-level score map for weighted pooling
        self.token_score = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Linear(hidden_dim, 1, bias=True),
        )

        # fused global feature refinement
        self.global_proj = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim, bias=True),
        )

        # bbox regression head -> normalized cxcywh
        self.bbox_head = MLP(
            in_dim=dim,
            hidden_dim=hidden_dim,
            out_dim=4,
            num_layers=num_layers,
            act_layer=act_layer,
            drop=drop,
            out_activation="sigmoid",
        )

        # final objectness score head
        self.score_head = MLP(
            in_dim=dim,
            hidden_dim=hidden_dim,
            out_dim=1,
            num_layers=max(1, num_layers - 1),
            act_layer=act_layer,
            drop=drop,
            out_activation="sigmoid" if score_sigmoid else None,
        )

    def weighted_pool(
        self,
        x: torch.Tensor,
        token_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, N, C]
            token_logits: [B, N, 1]

        Returns:
            pooled: [B, C]
            token_weights: [B, N, 1]
        """
        token_weights = F.softmax(token_logits, dim=1)  # over token dimension
        pooled = (x * token_weights).sum(dim=1)         # [B, C]
        return pooled, token_weights

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ):
        """
        Args:
            x: [B, N, C]
            return_aux: whether to return debug aux dict

        Returns:
            pred_boxes: [B, 4]   normalized cxcywh in [0,1]
            pred_scores: [B, 1]  score logits or sigmoid scores
            aux (optional): dict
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

        x_norm = self.norm(x)                     # [B, N, C]
        token_logits = self.token_score(x_norm)  # [B, N, 1]

        pooled, token_weights = self.weighted_pool(x_norm, token_logits)  # [B, C], [B, N, 1]
        pooled_refined = self.global_proj(pooled) + pooled                # [B, C]

        pred_boxes = self.bbox_head(pooled_refined)   # [B, 4], sigmoid => [0,1]
        pred_scores = self.score_head(pooled_refined) # [B, 1]

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "token_logits": token_logits,     # [B, N, 1]
                "token_weights": token_weights,   # [B, N, 1]
                "pooled": pooled,                 # [B, C]
                "pooled_refined": pooled_refined, # [B, C]
            }
            return pred_boxes, pred_scores, aux

        return pred_boxes, pred_scores

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, hidden_dim={self.hidden_dim}, "
            f"num_layers={self.num_layers}, score_sigmoid={self.score_sigmoid}"
        )


def build_box_head_from_config(cfg) -> BoxHead:
    return BoxHead(
        dim=cfg.model.embed_dim,
        hidden_dim=cfg.model.bbox_head_dim,
        num_layers=cfg.model.bbox_head_layers,
        act_layer=cfg.model.act_layer,
        drop=cfg.model.drop_rate,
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

    pred_boxes, pred_scores, aux = model(x, return_aux=True)

    print("=== BoxHead Test ===")
    print("input x         :", x.shape)
    print("pred_boxes      :", pred_boxes.shape)
    print("pred_scores     :", pred_scores.shape)
    print("token_logits    :", aux["token_logits"].shape)
    print("token_weights   :", aux["token_weights"].shape)
    print("pooled          :", aux["pooled"].shape)
    print("pooled_refined  :", aux["pooled_refined"].shape)
    print("boxes min/max   :", pred_boxes.min().item(), pred_boxes.max().item())