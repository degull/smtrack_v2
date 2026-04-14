# models/sasm_block.py

from __future__ import annotations
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from typing import Dict, Optional

import torch
import torch.nn as nn

from models.sasm import SASM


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


class FeedForward(nn.Module):
    """
    Standard token-wise FFN block.

    Input:
        x: [B, N, C]

    Output:
        y: [B, N, C]
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        act_layer: str = "gelu",
        drop: float = 0.0,
    ) -> None:
        super().__init__()

        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.act = build_activation(act_layer)
        self.drop1 = nn.Dropout(drop)

        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class SASMBlock(nn.Module):
    """
    SASM Block

    Structure:
        x
        -> Norm1
        -> SASM
        -> hidden-state reliability/correction update (optional)
        -> residual
        -> Norm2
        -> FFN
        -> residual

    Inputs:
        x:      [B, N, C]
        h_prev: [B, N, H] or None

    Outputs:
        y:      [B, N, C]
        h_next: [B, N, H]

    Reliability / correction:
        h_raw = SASM(x_t, h_prev)
        h_out = h_prev + r * (h_raw - h_prev) + delta_h
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: int = 256,
        mlp_ratio: float = 4.0,
        act_layer: str = "gelu",
        drop: float = 0.0,
        use_layernorm: bool = True,
        use_state_reliability: bool = False,
        reliability_hidden_dim: int = 128,
        reliability_use_sigmoid: bool = True,
        use_state_correction: bool = False,
        state_correction_hidden_dim: int = 128,
        state_correction_scale: float = 0.1,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if mlp_ratio <= 0:
            raise ValueError(f"mlp_ratio must be > 0, got {mlp_ratio}")

        self.dim = dim
        self.hidden_dim = hidden_dim
        self.mlp_ratio = mlp_ratio

        self.use_state_reliability = bool(use_state_reliability)
        self.reliability_hidden_dim = int(reliability_hidden_dim)
        self.reliability_use_sigmoid = bool(reliability_use_sigmoid)

        self.use_state_correction = bool(use_state_correction)
        self.state_correction_hidden_dim = int(state_correction_hidden_dim)
        self.state_correction_scale = float(state_correction_scale)

        self.norm1 = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

        self.sasm = SASM(
            dim=dim,
            hidden_dim=hidden_dim,
            act_layer=act_layer,
            drop=drop,
            use_layernorm=True,
            use_residual=True,
        )

        self.norm2 = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

        ffn_hidden_dim = int(dim * mlp_ratio)
        self.ffn = FeedForward(
            dim=dim,
            hidden_dim=ffn_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.ffn_gamma = nn.Parameter(torch.ones(1))

        # token summary from x for reliability/correction
        self.state_token_proj = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Dropout(drop),
        )

        # reliability gate r \in [0,1] if sigmoid enabled
        self.reliability_head = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, reliability_hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(reliability_hidden_dim, 1, bias=True),
        )

        # correction term delta_h
        self.correction_head = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, state_correction_hidden_dim, bias=True),
            build_activation(act_layer),
            nn.Dropout(drop),
            nn.Linear(state_correction_hidden_dim, hidden_dim, bias=True),
            nn.Tanh(),
        )

    def _build_state_context(
        self,
        x_sasm_in: torch.Tensor,
        h_prev: Optional[torch.Tensor],
        h_raw: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Build token-wise context for reliability / correction.

        x_sasm_in : [B, N, C]
        h_prev    : [B, N, H] or None
        h_raw     : [B, N, H]
        """
        token_ctx = self.state_token_proj(x_sasm_in)  # [B, N, H]

        if h_prev is None:
            prev_ctx = torch.zeros_like(h_raw)
        else:
            prev_ctx = h_prev

        raw_delta = h_raw - prev_ctx
        delta_norm = raw_delta.pow(2).mean(dim=-1, keepdim=True).sqrt()

        return {
            "token_ctx": token_ctx,
            "prev_ctx": prev_ctx,
            "raw_delta": raw_delta,
            "delta_norm": delta_norm,
        }

    def _apply_state_reliability_and_correction(
        self,
        x_sasm_in: torch.Tensor,
        h_prev: Optional[torch.Tensor],
        h_raw: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Returns:
            {
                "h_out": ...,
                "reliability": [B,N,1],
                "delta_h": [B,N,H],
                "delta_norm": [B,N,1],
            }
        """
        if h_prev is None:
            return {
                "h_out": h_raw,
                "reliability": torch.ones(
                    h_raw.shape[0], h_raw.shape[1], 1,
                    device=h_raw.device,
                    dtype=h_raw.dtype,
                ),
                "delta_h": torch.zeros_like(h_raw),
                "delta_norm": torch.zeros(
                    h_raw.shape[0], h_raw.shape[1], 1,
                    device=h_raw.device,
                    dtype=h_raw.dtype,
                ),
            }

        ctx = self._build_state_context(x_sasm_in, h_prev, h_raw)
        token_ctx = ctx["token_ctx"]
        prev_ctx = ctx["prev_ctx"]
        raw_delta = ctx["raw_delta"]
        delta_norm = ctx["delta_norm"]

        fuse = torch.cat([token_ctx, raw_delta], dim=-1)  # [B,N,2H]

        # reliability
        if self.use_state_reliability:
            reliability = self.reliability_head(fuse)  # [B,N,1]
            if self.reliability_use_sigmoid:
                reliability = torch.sigmoid(reliability)
        else:
            reliability = torch.ones(
                h_raw.shape[0], h_raw.shape[1], 1,
                device=h_raw.device,
                dtype=h_raw.dtype,
            )

        # correction
        if self.use_state_correction:
            delta_h = self.correction_head(fuse) * self.state_correction_scale
        else:
            delta_h = torch.zeros_like(h_raw)

        h_out = prev_ctx + reliability * (h_raw - prev_ctx) + delta_h

        return {
            "h_out": h_out,
            "reliability": reliability,
            "delta_h": delta_h,
            "delta_norm": delta_norm,
        }

    def forward(
        self,
        x: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """
        Args:
            x: [B, N, C]
            h_prev: [B, N, H] or None
            return_aux: whether to return aux dict

        Returns:
            y: [B, N, C]
            h_next: [B, N, H]
            aux (optional): dict
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be torch.Tensor, got {type(x)}")
        if x.dim() != 3:
            raise ValueError(f"x must be [B, N, C], got shape {list(x.shape)}")
        if x.shape[-1] != self.dim:
            raise ValueError(
                f"Expected input channel dim={self.dim}, got {x.shape[-1]}"
            )

        if h_prev is not None:
            if not isinstance(h_prev, torch.Tensor):
                raise TypeError(f"h_prev must be torch.Tensor or None, got {type(h_prev)}")
            if h_prev.dim() != 3:
                raise ValueError(f"h_prev must be [B,N,H], got shape {list(h_prev.shape)}")
            if h_prev.shape[0] != x.shape[0] or h_prev.shape[1] != x.shape[1]:
                raise ValueError(
                    f"h_prev shape mismatch: x={list(x.shape)}, h_prev={list(h_prev.shape)}"
                )
            if h_prev.shape[2] != self.hidden_dim:
                raise ValueError(
                    f"h_prev hidden dim mismatch: expected {self.hidden_dim}, got {h_prev.shape[2]}"
                )

        # SASM branch
        x_sasm_in = self.norm1(x)
        x_sasm_out, h_raw, sasm_aux = self.sasm(
            x_sasm_in,
            h_prev=h_prev,
            return_aux=True,
        )

        # reliability / correction on hidden state
        state_update = self._apply_state_reliability_and_correction(
            x_sasm_in=x_sasm_in,
            h_prev=h_prev,
            h_raw=h_raw,
        )
        h_next = state_update["h_out"]

        # FFN branch
        x_ffn_in = self.norm2(x_sasm_out)
        x_ffn_update = self.ffn(x_ffn_in)
        y = x_sasm_out + self.ffn_gamma * x_ffn_update

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "sasm_input": x_sasm_in,
                "sasm_output": x_sasm_out,
                "ffn_input": x_ffn_in,
                "ffn_update": x_ffn_update,
                "ffn_gamma": self.ffn_gamma.detach(),
                "candidate": sasm_aux["candidate"],
                "input_gate": sasm_aux["input_gate"],
                "forget_gate": sasm_aux["forget_gate"],
                "prev_state_mod": sasm_aux["prev_state_mod"],
                "sasm_update": sasm_aux["update"],
                "sasm_gamma": sasm_aux["gamma"],
                "h_raw": h_raw,
                "h_next": h_next,
                "reliability": state_update["reliability"],
                "delta_h": state_update["delta_h"],
                "delta_norm": state_update["delta_norm"],
            }
            return y, h_next, aux

        return y, h_next

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, hidden_dim={self.hidden_dim}, "
            f"mlp_ratio={self.mlp_ratio}, "
            f"use_state_reliability={self.use_state_reliability}, "
            f"use_state_correction={self.use_state_correction}, "
            f"state_correction_scale={self.state_correction_scale}"
        )


def build_sasm_block_from_config(cfg) -> SASMBlock:
    return SASMBlock(
        dim=cfg.model.embed_dim,
        hidden_dim=cfg.model.hidden_dim,
        mlp_ratio=cfg.model.mlp_ratio,
        act_layer=cfg.model.act_layer,
        drop=cfg.model.drop_rate,
        use_layernorm=True,
        use_state_reliability=bool(getattr(cfg.model, "use_state_reliability", False)),
        reliability_hidden_dim=int(getattr(cfg.model, "reliability_hidden_dim", 128)),
        reliability_use_sigmoid=bool(getattr(cfg.model, "reliability_use_sigmoid", True)),
        use_state_correction=bool(getattr(cfg.model, "use_state_correction", False)),
        state_correction_hidden_dim=int(getattr(cfg.model, "state_correction_hidden_dim", 128)),
        state_correction_scale=float(getattr(cfg.model, "state_correction_scale", 0.1)),
    )


if __name__ == "__main__":
    import os
    import sys

    ROOT = os.path.dirname(os.path.dirname(__file__))
    if ROOT not in sys.path:
        sys.path.append(ROOT)

    from configs.default import get_config

    cfg = get_config()
    model = build_sasm_block_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)

    # case 1: no previous state
    y1, h1, aux1 = model(x, h_prev=None, return_aux=True)

    print("=== SASMBlock Test: Case 1 (h_prev=None) ===")
    print("input x       :", x.shape)
    print("output y      :", y1.shape)
    print("hidden h1     :", h1.shape)
    print("sasm_input    :", aux1["sasm_input"].shape)
    print("sasm_output   :", aux1["sasm_output"].shape)
    print("ffn_input     :", aux1["ffn_input"].shape)
    print("ffn_update    :", aux1["ffn_update"].shape)
    print("input_gate    :", aux1["input_gate"].shape)
    print("forget_gate   :", aux1["forget_gate"].shape)
    print("sasm_update   :", aux1["sasm_update"].shape)
    print("reliability   :", aux1["reliability"].shape)
    print("delta_h       :", aux1["delta_h"].shape)
    print("ffn_gamma     :", aux1["ffn_gamma"].shape)

    # case 2: with previous state
    y2, h2, aux2 = model(x, h_prev=h1, return_aux=True)

    print("\n=== SASMBlock Test: Case 2 (with h_prev) ===")
    print("input x       :", x.shape)
    print("prev state    :", h1.shape)
    print("output y      :", y2.shape)
    print("hidden h2     :", h2.shape)
    print("sasm_input    :", aux2["sasm_input"].shape)
    print("sasm_output   :", aux2["sasm_output"].shape)
    print("ffn_input     :", aux2["ffn_input"].shape)
    print("ffn_update    :", aux2["ffn_update"].shape)
    print("input_gate    :", aux2["input_gate"].shape)
    print("forget_gate   :", aux2["forget_gate"].shape)
    print("sasm_update   :", aux2["sasm_update"].shape)
    print("reliability   :", aux2["reliability"].shape)
    print("delta_h       :", aux2["delta_h"].shape)
    print("delta_norm    :", aux2["delta_norm"].shape)
    print("ffn_gamma     :", aux2["ffn_gamma"].shape)