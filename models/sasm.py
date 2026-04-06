# models/sasm.py

from __future__ import annotations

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


class SASM(nn.Module):
    """
    State-Aware State Space Module

    Purpose:
        Update per-token hidden state using current token features,
        then project the updated state back to token space.

    Inputs:
        x:       [B, N, C]
        h_prev:  [B, N, H] or None

    Outputs:
        y:       [B, N, C]
        h_next:  [B, N, H]

    Main idea:
        1) Normalize current tokens
        2) Project tokens into state update space
        3) Compute input gate and forget gate
        4) Update hidden state
        5) Project updated hidden state back to token feature space
        6) Residual add with input tokens

    Notes:
        - This is a stable project-ready SASM core for your current modular tracker.
        - Hidden state is token-aligned: one state per token.
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: int = 256,
        act_layer: str = "gelu",
        drop: float = 0.0,
        use_layernorm: bool = True,
        use_residual: bool = True,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")

        self.dim = dim
        self.hidden_dim = hidden_dim
        self.use_residual = use_residual

        self.in_norm = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

        # input -> state candidate
        self.x_proj = nn.Linear(dim, hidden_dim, bias=True)

        # gates
        self.in_gate = nn.Linear(dim, hidden_dim, bias=True)
        self.forget_gate = nn.Linear(dim, hidden_dim, bias=True)

        # optional state-conditioned modulation
        self.state_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)

        self.act = build_activation(act_layer)
        self.drop = nn.Dropout(drop)

        # state -> output token
        self.out_norm = nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity()
        self.out_proj = nn.Linear(hidden_dim, dim, bias=True)

        # residual scaling
        self.gamma = nn.Parameter(torch.ones(1))

    def init_state(
        self,
        batch_size: int,
        num_tokens: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """
        Initialize hidden state.

        Returns:
            h0: [B, N, H]
        """
        return torch.zeros(
            batch_size,
            num_tokens,
            self.hidden_dim,
            device=device,
            dtype=dtype,
        )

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

        B, N, C = x.shape
        if C != self.dim:
            raise ValueError(f"Expected input dim={self.dim}, got {C}")

        if h_prev is None:
            h_prev = self.init_state(
                batch_size=B,
                num_tokens=N,
                device=x.device,
                dtype=x.dtype,
            )
        else:
            if not isinstance(h_prev, torch.Tensor):
                raise TypeError(f"h_prev must be torch.Tensor or None, got {type(h_prev)}")
            if h_prev.dim() != 3:
                raise ValueError(f"h_prev must be [B, N, H], got shape {list(h_prev.shape)}")
            if h_prev.shape[0] != B or h_prev.shape[1] != N or h_prev.shape[2] != self.hidden_dim:
                raise ValueError(
                    f"h_prev shape mismatch: expected [{B}, {N}, {self.hidden_dim}], "
                    f"got {list(h_prev.shape)}"
                )

        x_norm = self.in_norm(x)  # [B, N, C]

        candidate = self.act(self.x_proj(x_norm))        # [B, N, H]
        input_gate = torch.sigmoid(self.in_gate(x_norm)) # [B, N, H]
        forget_gate = torch.sigmoid(self.forget_gate(x_norm))  # [B, N, H]

        # simple state-aware modulation
        prev_state_mod = self.act(self.state_proj(h_prev))     # [B, N, H]

        # selective state update
        h_next = forget_gate * h_prev + input_gate * (candidate + prev_state_mod)
        h_next = self.drop(h_next)

        state_out = self.out_norm(h_next)              # [B, N, H]
        update = self.out_proj(state_out)              # [B, N, C]
        update = self.drop(update)

        if self.use_residual:
            y = x + self.gamma * update
        else:
            y = self.gamma * update

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "candidate": candidate,
                "input_gate": input_gate,
                "forget_gate": forget_gate,
                "prev_state_mod": prev_state_mod,
                "update": update,
                "gamma": self.gamma.detach(),
            }
            return y, h_next, aux

        return y, h_next

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, hidden_dim={self.hidden_dim}, "
            f"use_residual={self.use_residual}"
        )


def build_sasm_from_config(cfg) -> SASM:
    return SASM(
        dim=cfg.model.embed_dim,
        hidden_dim=cfg.model.hidden_dim,
        act_layer=cfg.model.act_layer,
        drop=cfg.model.drop_rate,
        use_layernorm=True,
        use_residual=True,
    )


if __name__ == "__main__":
    import os
    import sys

    ROOT = os.path.dirname(os.path.dirname(__file__))
    if ROOT not in sys.path:
        sys.path.append(ROOT)

    from configs.default import get_config

    cfg = get_config()
    model = build_sasm_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)

    # case 1: no previous state
    y1, h1, aux1 = model(x, h_prev=None, return_aux=True)

    print("=== SASM Test: Case 1 (h_prev=None) ===")
    print("input x       :", x.shape)
    print("output y      :", y1.shape)
    print("hidden h1     :", h1.shape)
    print("candidate     :", aux1["candidate"].shape)
    print("input_gate    :", aux1["input_gate"].shape)
    print("forget_gate   :", aux1["forget_gate"].shape)
    print("update        :", aux1["update"].shape)
    print("gamma         :", aux1["gamma"].shape)

    # case 2: with previous state
    y2, h2, aux2 = model(x, h_prev=h1, return_aux=True)

    print("\n=== SASM Test: Case 2 (with h_prev) ===")
    print("input x       :", x.shape)
    print("prev state    :", h1.shape)
    print("output y      :", y2.shape)
    print("hidden h2     :", h2.shape)
    print("candidate     :", aux2["candidate"].shape)
    print("input_gate    :", aux2["input_gate"].shape)
    print("forget_gate   :", aux2["forget_gate"].shape)
    print("update        :", aux2["update"].shape)
    print("gamma         :", aux2["gamma"].shape)