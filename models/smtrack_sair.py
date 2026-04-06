# models/smtrack_sair.py

from __future__ import annotations
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from typing import Dict, Optional, Tuple
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from models.patch_embed import build_patch_embed_from_config
from models.tgsn import build_tgsn_from_config
from models.sasm_backbone import build_sasm_backbone_from_config
from models.sa_assm import build_sa_assm_from_config
from models.air import build_air_from_config
from models.box_head import build_box_head_from_config


class SMTrackSAIR(nn.Module):
    """
    SMTrack-SAIR
    ------------------------------------------------------
    Full pipeline:
        template/search image
            -> PatchEmbed
            -> TGSN (optional)
            -> SASM Backbone
            -> SA-ASSM (optional)
            -> AIR (optional)
            -> BoxHead

    Inputs:
        template: [B, 3, Ht, Wt]
        search:   [B, 3, Hs, Ws]
        h_prev_list:
            - None
            - or list of per-block hidden states, each [B, Ns, hidden_dim]

    Outputs:
        dict with:
            pred_boxes:  [B, 4]  normalized cxcywh
            pred_scores: [B, 1]  logits
            h_next_list: list of per-block hidden states

    Optional:
        return_aux=True returns intermediate tensors / aux info
    """

    def __init__(self, cfg) -> None:
        super().__init__()

        self.cfg = cfg
        self.embed_dim = cfg.model.embed_dim
        self.hidden_dim = cfg.model.hidden_dim
        self.num_sasm_blocks = cfg.model.num_sasm_blocks

        self.use_tgsn = bool(cfg.model.use_tgsn)
        self.use_sa_assm = bool(cfg.model.use_sa_assm)
        self.use_air = bool(cfg.model.use_air)

        self.patch_embed = build_patch_embed_from_config(cfg)

        self.tgsn = build_tgsn_from_config(cfg) if self.use_tgsn else None
        self.backbone = build_sasm_backbone_from_config(cfg)
        self.sa_assm = build_sa_assm_from_config(cfg) if self.use_sa_assm else None
        self.air = build_air_from_config(cfg) if self.use_air else None
        self.box_head = build_box_head_from_config(cfg)

    def init_state_list(
        self,
        batch_size: int,
        num_search_tokens: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> List[torch.Tensor]:
        """
        Initialize backbone hidden state list.
        """
        return self.backbone.init_state_list(
            batch_size=batch_size,
            num_tokens=num_search_tokens,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
        h_prev_list: Optional[Sequence[Optional[torch.Tensor]]] = None,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        """
        Args:
            template: [B, 3, Ht, Wt]
            search:   [B, 3, Hs, Ws]
            h_prev_list: previous hidden states for backbone blocks
            return_aux: whether to include intermediate outputs

        Returns:
            output dict:
                {
                    "pred_boxes": [B, 4],
                    "pred_scores": [B, 1],
                    "h_next_list": list of [B, Ns, H],
                    ...
                }
        """
        if not isinstance(template, torch.Tensor):
            raise TypeError(f"template must be torch.Tensor, got {type(template)}")
        if not isinstance(search, torch.Tensor):
            raise TypeError(f"search must be torch.Tensor, got {type(search)}")

        if template.dim() != 4:
            raise ValueError(
                f"template must be [B, C, H, W], got shape {list(template.shape)}"
            )
        if search.dim() != 4:
            raise ValueError(
                f"search must be [B, C, H, W], got shape {list(search.shape)}"
            )

        # --------------------------------------------------
        # 1) Patch Embedding
        # --------------------------------------------------
        template_tokens, search_tokens, template_grid, search_grid = self.patch_embed(
            template, search
        )

        # --------------------------------------------------
        # 2) TGSN (optional)
        # --------------------------------------------------
        if self.use_tgsn:
            search_tokens_refined, tgsn_aux = self.tgsn(
                template_tokens,
                search_tokens,
                return_aux=True,
            )
        else:
            search_tokens_refined = search_tokens
            tgsn_aux = None

        # --------------------------------------------------
        # 3) SASM Backbone
        # --------------------------------------------------
        backbone_out, h_next_list, backbone_aux = self.backbone(
            search_tokens_refined,
            h_prev_list=h_prev_list,
            return_aux=True,
        )

        # --------------------------------------------------
        # 4) SA-ASSM (optional)
        # --------------------------------------------------
        if self.use_sa_assm:
            sa_assm_out, sa_assm_aux = self.sa_assm(
                backbone_out,
                return_aux=True,
            )
        else:
            sa_assm_out = backbone_out
            sa_assm_aux = None

        # --------------------------------------------------
        # 5) AIR (optional)
        # --------------------------------------------------
        if self.use_air:
            air_out, air_aux = self.air(
                sa_assm_out,
                return_aux=True,
            )
        else:
            air_out = sa_assm_out
            air_aux = None

        # --------------------------------------------------
        # 6) Box Head
        # --------------------------------------------------
        pred_boxes, pred_scores, box_aux = self.box_head(
            air_out,
            return_aux=True,
        )

        output: Dict[str, Any] = {
            "pred_boxes": pred_boxes,       # [B, 4]
            "pred_scores": pred_scores,     # [B, 1]
            "h_next_list": h_next_list,     # list of [B, Ns, H]
        }

        if return_aux:
            output.update(
                {
                    "template_tokens": template_tokens,
                    "search_tokens": search_tokens,
                    "search_tokens_refined": search_tokens_refined,
                    "backbone_out": backbone_out,
                    "sa_assm_out": sa_assm_out,
                    "air_out": air_out,
                    "template_grid": template_grid,
                    "search_grid": search_grid,
                    "tgsn_aux": tgsn_aux,
                    "backbone_aux": backbone_aux,
                    "sa_assm_aux": sa_assm_aux,
                    "air_aux": air_aux,
                    "box_aux": box_aux,
                }
            )

        return output

    def extra_repr(self) -> str:
        return (
            f"use_tgsn={self.use_tgsn}, "
            f"use_sa_assm={self.use_sa_assm}, "
            f"use_air={self.use_air}, "
            f"embed_dim={self.embed_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"num_sasm_blocks={self.num_sasm_blocks}"
        )


def build_smtrack_sair_from_config(cfg) -> SMTrackSAIR:
    return SMTrackSAIR(cfg)


if __name__ == "__main__":
    import os
    import sys

    ROOT = os.path.dirname(os.path.dirname(__file__))
    if ROOT not in sys.path:
        sys.path.append(ROOT)

    from configs.default import get_config

    cfg = get_config()
    model = build_smtrack_sair_from_config(cfg)

    template = torch.randn(
        2,
        cfg.model.in_chans,
        cfg.model.template_size,
        cfg.model.template_size,
    )
    search = torch.randn(
        2,
        cfg.model.in_chans,
        cfg.model.search_size,
        cfg.model.search_size,
    )

    # case 1: no previous hidden state
    out1 = model(template, search, h_prev_list=None, return_aux=True)

    print("=== SMTrack-SAIR Test: Case 1 (h_prev_list=None) ===")
    print("template input       :", template.shape)
    print("search input         :", search.shape)
    print("template tokens      :", out1["template_tokens"].shape)
    print("search tokens        :", out1["search_tokens"].shape)
    print("search refined       :", out1["search_tokens_refined"].shape)
    print("backbone out         :", out1["backbone_out"].shape)
    print("sa_assm out          :", out1["sa_assm_out"].shape)
    print("air out              :", out1["air_out"].shape)
    print("pred_boxes           :", out1["pred_boxes"].shape)
    print("pred_scores          :", out1["pred_scores"].shape)
    print("template grid        :", out1["template_grid"])
    print("search grid          :", out1["search_grid"])
    print("num hidden states    :", len(out1["h_next_list"]))
    print("hidden[0]            :", out1["h_next_list"][0].shape)
    print("hidden[-1]           :", out1["h_next_list"][-1].shape)

    # case 2: reuse hidden state
    out2 = model(template, search, h_prev_list=out1["h_next_list"], return_aux=True)

    print("\n=== SMTrack-SAIR Test: Case 2 (with h_prev_list) ===")
    print("pred_boxes           :", out2["pred_boxes"].shape)
    print("pred_scores          :", out2["pred_scores"].shape)
    print("num hidden states    :", len(out2["h_next_list"]))
    print("hidden[0]            :", out2["h_next_list"][0].shape)
    print("hidden[-1]           :", out2["h_next_list"][-1].shape)