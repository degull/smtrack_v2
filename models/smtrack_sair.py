from __future__ import annotations
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from models.patch_embed import build_patch_embed_from_config
from models.tgsn import build_tgsn_from_config
from models.sasm_backbone import build_sasm_backbone_from_config
from models.sa_assm import build_sa_assm_from_config
from models.air import build_air_from_config
from models.box_head import build_box_head_from_config
from models.recovery_head import build_recovery_head_from_config


TensorOrNoneList = Optional[Sequence[Optional[torch.Tensor]]]


class SMTrackSAIR(nn.Module):
    """
    SMTrack-SAIR
    ------------------------------------------------------
    Pipeline:
        template/search
            -> PatchEmbed
            -> TGSN (template-guided semantic alignment)
            -> SASM Backbone (temporal modeling)
            -> SA-ASSM (optional relational refinement)
            -> AIR (optional adaptive blending between backbone/refine branches)
            -> BoxHead
            -> RecoveryHead (parallel branch, optional)

    Supported template inputs:
        1) Single template
            template: [B, 3, Ht, Wt]

        2) Multi-template
            template: [B, Tt, 3, Ht, Wt]

    Supported search inputs:
        1) Single search
            search: [B, 3, Hs, Ws]

        2) Sequence search (via forward_sequence)
            search_seq: [B, Ts, 3, Hs, Ws]

    Hidden states:
        h_prev_list:
            - None
            - list of per-block hidden states

    Outputs (forward):
        {
            "pred_boxes":       [B, 4],
            "pred_scores":      [B, 1],
            "recovery_boxes":   [B, 4] (optional if use_recovery_head=False -> fallback to pred_boxes)
            "recovery_scores":  [B, 1] (optional if use_recovery_head=False -> fallback to pred_scores)
            "h_next_list":      list[tensor],
        }

    Outputs (forward_sequence):
        {
            "pred_boxes_seq":      [B, Ts, 4],
            "pred_scores_seq":     [B, Ts, 1],
            "recovery_boxes_seq":  [B, Ts, 4],
            "recovery_scores_seq": [B, Ts, 1],
            "h_next_list":         final state list,
            "step_outputs":        list of per-step outputs,
        }
    """

    def __init__(self, cfg) -> None:
        super().__init__()

        self.cfg = cfg
        self.embed_dim = cfg.model.embed_dim
        self.hidden_dim = cfg.model.hidden_dim
        self.num_sasm_blocks = cfg.model.num_sasm_blocks

        self.use_tgsn = bool(getattr(cfg.model, "use_tgsn", True))
        self.use_sa_assm = bool(getattr(cfg.model, "use_sa_assm", True))
        self.use_air = bool(getattr(cfg.model, "use_air", True))
        self.use_recovery_head = bool(getattr(cfg.model, "use_recovery_head", True))

        # multi-template aggregation mode: mean | first | last
        self.template_fusion = str(getattr(cfg.model, "template_fusion", "mean")).lower()

        self.patch_embed = build_patch_embed_from_config(cfg)
        self.tgsn = build_tgsn_from_config(cfg) if self.use_tgsn else None
        self.backbone = build_sasm_backbone_from_config(cfg)
        self.sa_assm = build_sa_assm_from_config(cfg) if self.use_sa_assm else None
        self.air = build_air_from_config(cfg) if self.use_air else None
        self.box_head = build_box_head_from_config(cfg)
        self.recovery_head = build_recovery_head_from_config(cfg) if self.use_recovery_head else None

    def init_state_list(
        self,
        batch_size: int,
        num_search_tokens: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> List[torch.Tensor]:
        return self.backbone.init_state_list(
            batch_size=batch_size,
            num_tokens=num_search_tokens,
            device=device,
            dtype=dtype,
        )

    def _validate_single_search(self, search: torch.Tensor) -> None:
        if not isinstance(search, torch.Tensor):
            raise TypeError(f"search must be torch.Tensor, got {type(search)}")
        if search.dim() != 4:
            raise ValueError(f"search must be [B,C,H,W], got shape {list(search.shape)}")

    def _validate_template_input(self, template: torch.Tensor) -> None:
        if not isinstance(template, torch.Tensor):
            raise TypeError(f"template must be torch.Tensor, got {type(template)}")
        if template.dim() not in (4, 5):
            raise ValueError(
                f"template must be [B,C,H,W] or [B,T,C,H,W], got shape {list(template.shape)}"
            )

    def _extract_temporal_ref(
        self,
        h_prev_list: TensorOrNoneList,
        fallback_x: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """
        Use last hidden state as temporal reference when possible.
        If shape mismatch, safely return None.
        """
        if h_prev_list is None or len(h_prev_list) == 0:
            return None

        temporal_ref = h_prev_list[-1]
        if temporal_ref is None:
            return None

        if not isinstance(temporal_ref, torch.Tensor):
            return None

        # Allow [B, N, C]
        if temporal_ref.dim() == 3 and temporal_ref.shape[0] == fallback_x.shape[0]:
            return temporal_ref

        # Allow [B, C]
        if temporal_ref.dim() == 2 and temporal_ref.shape[0] == fallback_x.shape[0]:
            return temporal_ref

        return None

    def _fuse_template_tokens(
        self,
        template_tokens_list: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Fuse multi-template tokens into one template token set.
        Each entry: [B, Nt, C]
        Output: [B, Nt, C]
        """
        if len(template_tokens_list) == 0:
            raise ValueError("template_tokens_list must not be empty")

        if len(template_tokens_list) == 1:
            return template_tokens_list[0]

        stacked = torch.stack(template_tokens_list, dim=1)  # [B, Tt, Nt, C]

        if self.template_fusion == "mean":
            return stacked.mean(dim=1)
        elif self.template_fusion == "first":
            return stacked[:, 0]
        elif self.template_fusion == "last":
            return stacked[:, -1]
        else:
            raise ValueError(
                f"Unsupported template_fusion={self.template_fusion}. "
                f"Use one of ['mean', 'first', 'last']."
            )

    def _encode_single_template_and_search(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int], Tuple[int, int]]:
        """
        Single-template encoding.
        template: [B,C,H,W]
        search  : [B,C,H,W]
        """
        template_tokens, search_tokens, template_grid, search_grid = self.patch_embed(
            template,
            search,
        )
        return template_tokens, search_tokens, template_grid, search_grid

    def _encode_multi_template_and_search(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Union[Tuple[int, int], List[Tuple[int, int]]], Tuple[int, int]]:
        """
        Handles:
            template: [B,C,H,W] or [B,Tt,C,H,W]
            search  : [B,C,H,W]

        Returns:
            fused_template_tokens: [B,Nt,C]
            search_tokens        : [B,Ns,C]
            template_grid_info   : tuple or list[tuple]
            search_grid          : tuple
        """
        self._validate_template_input(template)
        self._validate_single_search(search)

        if template.dim() == 4:
            template_tokens, search_tokens, template_grid, search_grid = self._encode_single_template_and_search(
                template, search
            )
            return template_tokens, search_tokens, template_grid, search_grid

        # multi-template: [B, Tt, C, H, W]
        B, Tt, C, Ht, Wt = template.shape
        template_tokens_list: List[torch.Tensor] = []
        template_grids: List[Tuple[int, int]] = []
        search_tokens_ref: Optional[torch.Tensor] = None
        search_grid_ref: Optional[Tuple[int, int]] = None

        for t in range(Tt):
            template_t = template[:, t]  # [B,C,H,W]
            template_tokens_t, search_tokens_t, template_grid_t, search_grid_t = self._encode_single_template_and_search(
                template_t,
                search,
            )
            template_tokens_list.append(template_tokens_t)
            template_grids.append(template_grid_t)

            if search_tokens_ref is None:
                search_tokens_ref = search_tokens_t
                search_grid_ref = search_grid_t

        fused_template_tokens = self._fuse_template_tokens(template_tokens_list)

        assert search_tokens_ref is not None
        assert search_grid_ref is not None

        return fused_template_tokens, search_tokens_ref, template_grids, search_grid_ref

    def forward(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
        h_prev_list: TensorOrNoneList = None,
        prev_box: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        """
        Single-step forward.

        template:
            [B,C,H,W] or [B,Tt,C,H,W]
        search:
            [B,C,H,W]
        prev_box:
            optional [B,4] normalized cxcywh
        """
        self._validate_template_input(template)
        self._validate_single_search(search)

        # --------------------------------------------------
        # 1) Patch Embedding (+ multi-template support)
        # --------------------------------------------------
        template_tokens, search_tokens, template_grid, search_grid = self._encode_multi_template_and_search(
            template,
            search,
        )

        # --------------------------------------------------
        # 2) TGSN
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
        # temporal reference for SA-ASSM / residual box head
        # --------------------------------------------------
        temporal_ref = self._extract_temporal_ref(
            h_prev_list=h_prev_list,
            fallback_x=backbone_out,
        )

        # --------------------------------------------------
        # 4) SA-ASSM
        # --------------------------------------------------
        if self.use_sa_assm:
            sa_assm_out, sa_assm_aux = self.sa_assm(
                backbone_out,
                search_grid=search_grid,
                temporal_ref=temporal_ref,
                return_aux=True,
            )
        else:
            sa_assm_out = backbone_out
            sa_assm_aux = None

        # --------------------------------------------------
        # 5) AIR
        # --------------------------------------------------
        if self.use_air:
            air_out, air_aux = self.air(
                base_feat=backbone_out,
                refine_feat=sa_assm_out,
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
            search_grid=search_grid,
            prev_box=prev_box,
            prev_state=temporal_ref,
            return_aux=True,
        )

        # --------------------------------------------------
        # 7) Recovery Head (parallel branch)
        # --------------------------------------------------
        if self.use_recovery_head and self.recovery_head is not None:
            recovery_boxes, recovery_scores, recovery_aux = self.recovery_head(
                air_out,
                return_aux=True,
            )
        else:
            recovery_boxes = pred_boxes
            recovery_scores = pred_scores
            recovery_aux = None

        output: Dict[str, Any] = {
            "pred_boxes": pred_boxes,
            "pred_scores": pred_scores,
            "recovery_boxes": recovery_boxes,
            "recovery_scores": recovery_scores,
            "h_next_list": h_next_list,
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
                    "temporal_ref": temporal_ref,
                    "prev_box": prev_box,
                    "tgsn_aux": tgsn_aux,
                    "backbone_aux": backbone_aux,
                    "sa_assm_aux": sa_assm_aux,
                    "air_aux": air_aux,
                    "box_aux": box_aux,
                    "recovery_aux": recovery_aux,
                }
            )

        return output

    def forward_sequence(
        self,
        template: torch.Tensor,
        search_seq: torch.Tensor,
        h_prev_list: TensorOrNoneList = None,
        prev_box: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        detach_between_steps: bool = False,
    ) -> Dict[str, Any]:
        """
        Sequence forward.

        template:
            [B,C,H,W] or [B,Tt,C,H,W]

        search_seq:
            [B,Ts,C,H,W]

        prev_box:
            optional initial previous box [B,4]

        Returns:
            {
                "pred_boxes_seq":      [B,Ts,4],
                "pred_scores_seq":     [B,Ts,1],
                "recovery_boxes_seq":  [B,Ts,4],
                "recovery_scores_seq": [B,Ts,1],
                "h_next_list":         final state list,
                "step_outputs":        list[dict] (optional/detail)
            }
        """
        self._validate_template_input(template)

        if not isinstance(search_seq, torch.Tensor):
            raise TypeError(f"search_seq must be torch.Tensor, got {type(search_seq)}")
        if search_seq.dim() != 5:
            raise ValueError(
                f"search_seq must be [B,Ts,C,H,W], got shape {list(search_seq.shape)}"
            )

        B, Ts, C, H, W = search_seq.shape

        step_outputs: List[Dict[str, Any]] = []
        pred_boxes_list: List[torch.Tensor] = []
        pred_scores_list: List[torch.Tensor] = []
        recovery_boxes_list: List[torch.Tensor] = []
        recovery_scores_list: List[torch.Tensor] = []

        state_list = h_prev_list
        prev_box_step = prev_box

        for t in range(Ts):
            search_t = search_seq[:, t]  # [B,C,H,W]

            out_t = self.forward(
                template=template,
                search=search_t,
                h_prev_list=state_list,
                prev_box=prev_box_step,
                return_aux=return_aux,
            )

            pred_boxes_list.append(out_t["pred_boxes"])
            pred_scores_list.append(out_t["pred_scores"])
            recovery_boxes_list.append(out_t["recovery_boxes"])
            recovery_scores_list.append(out_t["recovery_scores"])

            state_list = out_t["h_next_list"]
            prev_box_step = out_t["pred_boxes"].detach()

            if detach_between_steps and state_list is not None:
                detached = []
                for s in state_list:
                    if torch.is_tensor(s):
                        detached.append(s.detach())
                    else:
                        detached.append(s)
                state_list = detached

            step_outputs.append(out_t)

        pred_boxes_seq = torch.stack(pred_boxes_list, dim=1)         # [B,Ts,4]
        pred_scores_seq = torch.stack(pred_scores_list, dim=1)       # [B,Ts,1]
        recovery_boxes_seq = torch.stack(recovery_boxes_list, dim=1) # [B,Ts,4]
        recovery_scores_seq = torch.stack(recovery_scores_list, dim=1) # [B,Ts,1]

        output: Dict[str, Any] = {
            "pred_boxes_seq": pred_boxes_seq,
            "pred_scores_seq": pred_scores_seq,
            "recovery_boxes_seq": recovery_boxes_seq,
            "recovery_scores_seq": recovery_scores_seq,
            "h_next_list": state_list,
        }

        if return_aux:
            output["step_outputs"] = step_outputs

        return output

    def extra_repr(self) -> str:
        return (
            f"use_tgsn={self.use_tgsn}, "
            f"use_sa_assm={self.use_sa_assm}, "
            f"use_air={self.use_air}, "
            f"use_recovery_head={self.use_recovery_head}, "
            f"template_fusion={self.template_fusion}, "
            f"embed_dim={self.embed_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"num_sasm_blocks={self.num_sasm_blocks}"
        )


def build_smtrack_sair_from_config(cfg) -> SMTrackSAIR:
    return SMTrackSAIR(cfg)


if __name__ == "__main__":
    from configs.default import get_config

    cfg = get_config()
    model = build_smtrack_sair_from_config(cfg)

    # --------------------------------------------------
    # Case 1: single template + single search
    # --------------------------------------------------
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
    prev_box = torch.rand(2, 4)

    out1 = model(template, search, h_prev_list=None, prev_box=prev_box, return_aux=True)

    print("=== SMTrack-SAIR Test: Case 1 (single template, no prev state) ===")
    print("template input       :", template.shape)
    print("search input         :", search.shape)
    print("prev_box input       :", prev_box.shape)
    print("template tokens      :", out1["template_tokens"].shape)
    print("search tokens        :", out1["search_tokens"].shape)
    print("search refined       :", out1["search_tokens_refined"].shape)
    print("backbone out         :", out1["backbone_out"].shape)
    print("sa_assm out          :", out1["sa_assm_out"].shape)
    print("air out              :", out1["air_out"].shape)
    print("pred_boxes           :", out1["pred_boxes"].shape)
    print("pred_scores          :", out1["pred_scores"].shape)
    print("recovery_boxes       :", out1["recovery_boxes"].shape)
    print("recovery_scores      :", out1["recovery_scores"].shape)
    print("template grid        :", out1["template_grid"])
    print("search grid          :", out1["search_grid"])
    print("temporal_ref         :", None if out1["temporal_ref"] is None else out1["temporal_ref"].shape)
    print("num hidden states    :", len(out1["h_next_list"]))

    out2 = model(
        template,
        search,
        h_prev_list=out1["h_next_list"],
        prev_box=out1["pred_boxes"].detach(),
        return_aux=True,
    )

    print("\n=== SMTrack-SAIR Test: Case 2 (reuse prev state) ===")
    print("pred_boxes           :", out2["pred_boxes"].shape)
    print("pred_scores          :", out2["pred_scores"].shape)
    print("recovery_boxes       :", out2["recovery_boxes"].shape)
    print("recovery_scores      :", out2["recovery_scores"].shape)
    print("temporal_ref         :", None if out2["temporal_ref"] is None else out2["temporal_ref"].shape)
    print("num hidden states    :", len(out2["h_next_list"]))

    # --------------------------------------------------
    # Case 3: multi-template + single search
    # --------------------------------------------------
    multi_template = torch.randn(
        2,
        3,  # number of templates
        cfg.model.in_chans,
        cfg.model.template_size,
        cfg.model.template_size,
    )

    out3 = model(multi_template, search, h_prev_list=None, prev_box=prev_box, return_aux=True)

    print("\n=== SMTrack-SAIR Test: Case 3 (multi-template) ===")
    print("multi template input :", multi_template.shape)
    print("search input         :", search.shape)
    print("template tokens      :", out3["template_tokens"].shape)
    print("pred_boxes           :", out3["pred_boxes"].shape)
    print("pred_scores          :", out3["pred_scores"].shape)
    print("recovery_boxes       :", out3["recovery_boxes"].shape)
    print("recovery_scores      :", out3["recovery_scores"].shape)
    print("template grid        :", out3["template_grid"])
    print("search grid          :", out3["search_grid"])

    # --------------------------------------------------
    # Case 4: sequence forward
    # --------------------------------------------------
    search_seq = torch.randn(
        2,
        4,  # sequence length
        cfg.model.in_chans,
        cfg.model.search_size,
        cfg.model.search_size,
    )

    out4 = model.forward_sequence(
        template=multi_template,
        search_seq=search_seq,
        h_prev_list=None,
        prev_box=prev_box,
        return_aux=False,
        detach_between_steps=False,
    )

    print("\n=== SMTrack-SAIR Test: Case 4 (sequence forward) ===")
    print("search_seq input     :", search_seq.shape)
    print("pred_boxes_seq       :", out4["pred_boxes_seq"].shape)
    print("pred_scores_seq      :", out4["pred_scores_seq"].shape)
    print("recovery_boxes_seq   :", out4["recovery_boxes_seq"].shape)
    print("recovery_scores_seq  :", out4["recovery_scores_seq"].shape)
    print("num hidden states    :", len(out4["h_next_list"]))