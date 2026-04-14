# models/sasm_backbone.py

from __future__ import annotations
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from models.sasm_block import SASMBlock


class SASMBackbone(nn.Module):
    """
    SASM Backbone

    Stacks multiple SASMBlocks and manages per-block hidden states.

    Inputs:
        x: [B, N, C]
        h_prev_list:
            - None
            - or list of length depth
            - each element: [B, N, H]

    Outputs:
        y: [B, N, C]
        h_next_list: list of length depth, each [B, N, H]

    Notes:
        - Hidden state is maintained per block.
        - Each block receives its own previous hidden state.
        - Output token of one block becomes input token of next block.
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: int = 256,
        depth: int = 6,
        mlp_ratio: float = 4.0,
        act_layer: str = "gelu",
        drop: float = 0.0,
        use_layernorm: bool = True,
        out_norm: bool = True,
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
        if depth <= 0:
            raise ValueError(f"depth must be > 0, got {depth}")
        if mlp_ratio <= 0:
            raise ValueError(f"mlp_ratio must be > 0, got {mlp_ratio}")

        self.dim = dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.mlp_ratio = mlp_ratio

        self.use_state_reliability = bool(use_state_reliability)
        self.reliability_hidden_dim = int(reliability_hidden_dim)
        self.reliability_use_sigmoid = bool(reliability_use_sigmoid)
        self.use_state_correction = bool(use_state_correction)
        self.state_correction_hidden_dim = int(state_correction_hidden_dim)
        self.state_correction_scale = float(state_correction_scale)

        self.blocks = nn.ModuleList([
            SASMBlock(
                dim=dim,
                hidden_dim=hidden_dim,
                mlp_ratio=mlp_ratio,
                act_layer=act_layer,
                drop=drop,
                use_layernorm=use_layernorm,
                use_state_reliability=use_state_reliability,
                reliability_hidden_dim=reliability_hidden_dim,
                reliability_use_sigmoid=reliability_use_sigmoid,
                use_state_correction=use_state_correction,
                state_correction_hidden_dim=state_correction_hidden_dim,
                state_correction_scale=state_correction_scale,
            )
            for _ in range(depth)
        ])

        self.out_norm = nn.LayerNorm(dim) if out_norm else nn.Identity()

    def init_state_list(
        self,
        batch_size: int,
        num_tokens: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> List[torch.Tensor]:
        """
        Initialize per-block hidden states.

        Returns:
            list of length depth
            each: [B, N, H]
        """
        return [
            torch.zeros(
                batch_size,
                num_tokens,
                self.hidden_dim,
                device=device,
                dtype=dtype,
            )
            for _ in range(self.depth)
        ]

    def _validate_state_list(
        self,
        h_prev_list: Optional[Sequence[Optional[torch.Tensor]]],
        batch_size: int,
        num_tokens: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> List[Optional[torch.Tensor]]:
        """
        Validate or initialize previous state list.
        """
        if h_prev_list is None:
            return [None] * self.depth

        if not isinstance(h_prev_list, (list, tuple)):
            raise TypeError(
                f"h_prev_list must be None, list, or tuple, got {type(h_prev_list)}"
            )

        if len(h_prev_list) != self.depth:
            raise ValueError(
                f"h_prev_list length mismatch: expected {self.depth}, got {len(h_prev_list)}"
            )

        validated: List[Optional[torch.Tensor]] = []

        for i, h in enumerate(h_prev_list):
            if h is None:
                validated.append(None)
                continue

            if not isinstance(h, torch.Tensor):
                raise TypeError(
                    f"h_prev_list[{i}] must be torch.Tensor or None, got {type(h)}"
                )

            expected_shape = [batch_size, num_tokens, self.hidden_dim]
            actual_shape = list(h.shape)
            if actual_shape != expected_shape:
                raise ValueError(
                    f"h_prev_list[{i}] shape mismatch: expected {expected_shape}, got {actual_shape}"
                )

            if h.device != device:
                h = h.to(device=device)
            if h.dtype != dtype:
                h = h.to(dtype=dtype)

            validated.append(h)

        return validated

    def forward(
        self,
        x: torch.Tensor,
        h_prev_list: Optional[Sequence[Optional[torch.Tensor]]] = None,
        return_aux: bool = False,
    ):
        """
        Args:
            x: [B, N, C]
            h_prev_list: None or list of per-block hidden states
            return_aux: whether to return block-wise aux dict

        Returns:
            y: [B, N, C]
            h_next_list: list of length depth, each [B, N, H]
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

        h_prev_list = self._validate_state_list(
            h_prev_list=h_prev_list,
            batch_size=B,
            num_tokens=N,
            device=x.device,
            dtype=x.dtype,
        )

        h_next_list: List[torch.Tensor] = []
        block_outputs: List[torch.Tensor] = []
        block_aux_list: List[Dict[str, torch.Tensor]] = []

        # diagnostics
        reliability_list: List[torch.Tensor] = []
        delta_h_list: List[torch.Tensor] = []
        delta_norm_list: List[torch.Tensor] = []
        h_raw_list: List[torch.Tensor] = []

        y = x
        for i, block in enumerate(self.blocks):
            y, h_next, block_aux = block(
                y,
                h_prev=h_prev_list[i],
                return_aux=True,
            )
            h_next_list.append(h_next)
            block_outputs.append(y)

            if return_aux:
                block_aux_list.append(block_aux)

                if "reliability" in block_aux:
                    reliability_list.append(block_aux["reliability"])
                if "delta_h" in block_aux:
                    delta_h_list.append(block_aux["delta_h"])
                if "delta_norm" in block_aux:
                    delta_norm_list.append(block_aux["delta_norm"])
                if "h_raw" in block_aux:
                    h_raw_list.append(block_aux["h_raw"])

        y = self.out_norm(y)

        if return_aux:
            aux = {
                "block_outputs": block_outputs,
                "block_aux_list": block_aux_list,
                "reliability_list": reliability_list,
                "delta_h_list": delta_h_list,
                "delta_norm_list": delta_norm_list,
                "h_raw_list": h_raw_list,
            }

            if len(reliability_list) > 0:
                aux["reliability_mean_per_block"] = [
                    r.detach().mean() for r in reliability_list
                ]
            if len(delta_norm_list) > 0:
                aux["delta_norm_mean_per_block"] = [
                    d.detach().mean() for d in delta_norm_list
                ]

            return y, h_next_list, aux

        return y, h_next_list

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, hidden_dim={self.hidden_dim}, "
            f"depth={self.depth}, mlp_ratio={self.mlp_ratio}, "
            f"use_state_reliability={self.use_state_reliability}, "
            f"use_state_correction={self.use_state_correction}, "
            f"state_correction_scale={self.state_correction_scale}"
        )


def build_sasm_backbone_from_config(cfg) -> SASMBackbone:
    return SASMBackbone(
        dim=cfg.model.embed_dim,
        hidden_dim=cfg.model.hidden_dim,
        depth=cfg.model.num_sasm_blocks,
        mlp_ratio=cfg.model.mlp_ratio,
        act_layer=cfg.model.act_layer,
        drop=cfg.model.drop_rate,
        use_layernorm=True,
        out_norm=True,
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
    model = build_sasm_backbone_from_config(cfg)

    x = torch.randn(2, 256, cfg.model.embed_dim)

    # case 1: no previous states
    y1, h_list1, aux1 = model(x, h_prev_list=None, return_aux=True)

    print("=== SASMBackbone Test: Case 1 (h_prev_list=None) ===")
    print("input x         :", x.shape)
    print("output y1       :", y1.shape)
    print("num hidden      :", len(h_list1))
    print("hidden[0]       :", h_list1[0].shape)
    print("hidden[-1]      :", h_list1[-1].shape)
    print("num block out   :", len(aux1["block_outputs"]))
    print("block out[0]    :", aux1["block_outputs"][0].shape)
    print("block out[-1]   :", aux1["block_outputs"][-1].shape)
    print("num reliab      :", len(aux1["reliability_list"]))
    print("num delta_h     :", len(aux1["delta_h_list"]))
    print("num delta_norm  :", len(aux1["delta_norm_list"]))

    # case 2: with previous states
    y2, h_list2, aux2 = model(x, h_prev_list=h_list1, return_aux=True)

    print("\n=== SASMBackbone Test: Case 2 (with h_prev_list) ===")
    print("input x         :", x.shape)
    print("output y2       :", y2.shape)
    print("num hidden      :", len(h_list2))
    print("hidden[0]       :", h_list2[0].shape)
    print("hidden[-1]      :", h_list2[-1].shape)
    print("num block out   :", len(aux2["block_outputs"]))
    print("block out[0]    :", aux2["block_outputs"][0].shape)
    print("block out[-1]   :", aux2["block_outputs"][-1].shape)
    print("num reliab      :", len(aux2["reliability_list"]))
    print("num delta_h     :", len(aux2["delta_h_list"]))
    print("num delta_norm  :", len(aux2["delta_norm_list"]))
    if "reliability_mean_per_block" in aux2:
        print(
            "reliability mean:",
            [float(x.item()) for x in aux2["reliability_mean_per_block"]],
        )
    if "delta_norm_mean_per_block" in aux2:
        print(
            "delta norm mean :",
            [float(x.item()) for x in aux2["delta_norm_mean_per_block"]],
        )

    # explicit zero-init test
    h0 = model.init_state_list(
        batch_size=2,
        num_tokens=256,
        device=x.device,
        dtype=x.dtype,
    )
    print("\n=== init_state_list Test ===")
    print("num init states :", len(h0))
    print("init hidden[0]  :", h0[0].shape)
    print("init hidden[-1] :", h0[-1].shape)