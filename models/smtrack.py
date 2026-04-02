from typing import Any, Dict, List, Optional, Tuple

import os
import sys
import torch
import torch.nn as nn

if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from models.patch_embed import PatchEmbed
    from models.sasm_block import SASMBlock
    from models.box_head import BoxHead
except ModuleNotFoundError:
    from patch_embed import PatchEmbed
    from sasm_block import SASMBlock
    from box_head import BoxHead


MODEL_CONFIGS = {
    "SMTrack-S256": {
        "template_size": 256,
        "search_size": 256,
        "depth": 24,
        "dim": 384,
        "n_state": 16,
        "patch_size": 16,
        "template_area_factor": 4.0,
        "search_area_factor": 4.0,
    },
    "SMTrack-M256": {
        "template_size": 128,
        "search_size": 256,
        "depth": 32,
        "dim": 576,
        "n_state": 16,
        "patch_size": 16,
        "template_area_factor": 2.0,
        "search_area_factor": 4.0,
    },
    "SMTrack-M384": {
        "template_size": 192,
        "search_size": 384,
        "depth": 32,
        "dim": 576,
        "n_state": 16,
        "patch_size": 16,
        "template_area_factor": 2.0,
        "search_area_factor": 4.0,
    },
}


class SMTrack(nn.Module):
    def __init__(
        self,
        variant: str = "SMTrack-M256",
        num_templates: int = 4,
        correction_hidden_dim: Optional[int] = None,
        detach_prev_state: bool = False,
    ) -> None:
        super().__init__()
        cfg = MODEL_CONFIGS[variant]
        self.cfg = cfg
        self.variant = variant
        self.num_templates = num_templates

        self.patch_embed = PatchEmbed(
            in_chans=3,
            embed_dim=cfg["dim"],
            patch_size=cfg["patch_size"],
        )

        self.template_pos_embed = nn.Parameter(
            torch.zeros(1, (cfg["template_size"] // cfg["patch_size"]) ** 2, cfg["dim"])
        )
        self.search_pos_embed = nn.Parameter(
            torch.zeros(1, (cfg["search_size"] // cfg["patch_size"]) ** 2, cfg["dim"])
        )
        self.temporal_embed = nn.Parameter(torch.zeros(1, num_templates, cfg["dim"]))
        self.target_fg_embed = nn.Parameter(torch.zeros(1, 1, cfg["dim"]))
        self.target_bg_embed = nn.Parameter(torch.zeros(1, 1, cfg["dim"]))

        self.blocks = nn.ModuleList([
            SASMBlock(
                dim=cfg["dim"],
                n_state=cfg["n_state"],
                correction_hidden_dim=correction_hidden_dim,
                detach_prev_state=detach_prev_state,
            )
            for _ in range(cfg["depth"])
        ])

        self.box_head = BoxHead(cfg["dim"])

    def _make_target_embed(self, b: int, nt: int, lt: int, device: torch.device) -> torch.Tensor:
        return self.target_fg_embed.expand(b, lt, -1).unsqueeze(1).expand(b, nt, lt, -1).contiguous()

    def _aggregate_state_info(self, state_info_list: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        if len(state_info_list) == 0:
            return {}

        def _stack(key: str):
            vals = [info[key] for info in state_info_list if key in info]
            return torch.stack(vals, dim=0) if len(vals) > 0 else None

        out: Dict[str, torch.Tensor] = {}

        for key in [
            "reliability_mean",
            "inconsistency_mean",
            "score_peak_mean",
            "delta_corr_norm_mean",
            "state_change_norm_mean",
        ]:
            stack = _stack(key)
            if stack is not None:
                out[f"{key}_per_block"] = stack
                out[key] = stack.mean()

        return out

    def encode_templates(self, templates: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        b, nt, c, h, w = templates.shape
        x = templates.reshape(b * nt, c, h, w)
        x, hw = self.patch_embed(x)
        lt = x.size(1)
        d = x.size(2)

        x = x + self.template_pos_embed[:, :lt, :]
        x = x.reshape(b, nt, lt, d)

        t_embed = self.temporal_embed[:, :nt, :].unsqueeze(2)
        tg_embed = self._make_target_embed(b, nt, lt, x.device)
        x = x + t_embed + tg_embed
        return x, hw

    def encode_search(self, search: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        x, hw = self.patch_embed(search)
        ls = x.size(1)
        x = x + self.search_pos_embed[:, :ls, :]
        return x, hw

    def forward_train(self, templates: torch.Tensor, search: torch.Tensor) -> Dict[str, torch.Tensor]:
        ft, _ = self.encode_templates(templates)
        fs, search_hw = self.encode_search(search)

        ft = ft.flatten(1, 2)
        x = torch.cat([ft, fs], dim=1)

        hf_list: List[torch.Tensor] = []
        hb_list: List[torch.Tensor] = []
        state_info_list: List[Dict[str, Any]] = []

        # training에서는 previous score_peak가 없으므로 None
        for block in self.blocks:
            x, hf, hb, state_info = block(
                x,
                h_f_init=None,
                h_b_init=None,
                score_peak=None,
                return_state_info=True,
            )
            hf_list.append(hf)
            hb_list.append(hb)
            state_info_list.append(state_info)

        ls = fs.size(1)
        x_search = x[:, -ls:, :]

        pred = self.box_head(x_search, search_hw)
        pred["hf_list"] = hf_list
        pred["hb_list"] = hb_list
        pred["state_info_list"] = state_info_list
        pred["state_metrics"] = self._aggregate_state_info(state_info_list)
        pred["search_hw"] = search_hw
        return pred

    def scan_template_states(self, template: torch.Tensor) -> Dict[str, Any]:
        x, _ = self.patch_embed(template)
        lt = x.size(1)
        x = x + self.template_pos_embed[:, :lt, :]

        hfs: List[torch.Tensor] = []
        hbs: List[torch.Tensor] = []
        state_info_list: List[Dict[str, Any]] = []

        for block in self.blocks:
            x, hf, hb, state_info = block(
                x,
                h_f_init=None,
                h_b_init=None,
                score_peak=None,
                return_state_info=True,
            )
            hfs.append(hf)
            hbs.append(hb)
            state_info_list.append(state_info)

        # template scan은 box_head를 안 거치므로 초기 score_peak는 1로 둠
        b = template.shape[0]
        score_peak = torch.ones(b, 1, device=template.device, dtype=template.dtype)

        return {
            "hf": hfs,
            "hb": hbs,
            "score_peak": score_peak,
            "state_info_list": state_info_list,
            "state_metrics": self._aggregate_state_info(state_info_list),
        }

    def forward_infer(
        self,
        search: torch.Tensor,
        prev_states: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        x, search_hw = self.encode_search(search)

        prev_score_peak = prev_states.get("score_peak", None)

        new_hf: List[torch.Tensor] = []
        new_hb: List[torch.Tensor] = []
        state_info_list: List[Dict[str, Any]] = []

        for i, block in enumerate(self.blocks):
            prev_hf = prev_states["hf"][i]
            prev_hb = prev_states["hb"][i]

            x, hf, hb, state_info = block(
                x,
                h_f_init=prev_hf,
                h_b_init=prev_hb,
                score_peak=prev_score_peak,
                return_state_info=True,
            )
            new_hf.append(hf)
            new_hb.append(hb)
            state_info_list.append(state_info)

        pred = self.box_head(x, search_hw)
        pred["hf_list"] = new_hf
        pred["hb_list"] = new_hb
        pred["state_info_list"] = state_info_list
        pred["state_metrics"] = self._aggregate_state_info(state_info_list)
        pred["search_hw"] = search_hw
        return pred