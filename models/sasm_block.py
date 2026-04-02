from typing import Any, Dict, Optional, Tuple

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from models.sasm import SASM
except ModuleNotFoundError:
    from sasm import SASM

try:
    from models.state_correction import ReliabilityAwareStateUpdater
except ModuleNotFoundError:
    from state_correction import ReliabilityAwareStateUpdater


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight


def temporal_causal_flip(x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
    return x.flip(dims=[1])


class SASMBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_state: int = 16,
        conv_kernel: int = 3,
        correction_hidden_dim: Optional[int] = None,
        detach_prev_state: bool = False,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.x_proj = nn.Linear(dim, dim)
        self.z_proj = nn.Linear(dim, dim)

        self.conv_f = nn.Conv1d(dim, dim, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=dim)
        self.conv_b = nn.Conv1d(dim, dim, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=dim)

        self.sasm_f = SASM(dim, n_state)
        self.sasm_b = SASM(dim, n_state)

        self.out_proj = nn.Linear(dim, dim)

        self.state_updater_f = ReliabilityAwareStateUpdater(
            state_dim=dim,
            hidden_dim=correction_hidden_dim,
            detach_prev_state=detach_prev_state,
        )
        self.state_updater_b = ReliabilityAwareStateUpdater(
            state_dim=dim,
            hidden_dim=correction_hidden_dim,
            detach_prev_state=detach_prev_state,
        )

    def _conv1d_token(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = conv(x)
        x = x.transpose(1, 2)
        return F.silu(x)

    def _summarize_branch_info(
        self,
        info_f: Dict[str, torch.Tensor],
        info_b: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return {
            "reliability_f": info_f["reliability"],
            "reliability_b": info_b["reliability"],
            "inconsistency_f": info_f["inconsistency"],
            "inconsistency_b": info_b["inconsistency"],
            "score_peak_f": info_f["score_peak"],
            "score_peak_b": info_b["score_peak"],
            "delta_corr_f": info_f["delta_corr"],
            "delta_corr_b": info_b["delta_corr"],
            "delta_corr_norm_f": info_f["delta_corr_norm"],
            "delta_corr_norm_b": info_b["delta_corr_norm"],
            "state_change_norm_f": info_f["state_change_norm"],
            "state_change_norm_b": info_b["state_change_norm"],
            "reliability_mean": 0.5 * (info_f["reliability"].mean() + info_b["reliability"].mean()),
            "inconsistency_mean": 0.5 * (info_f["inconsistency"].mean() + info_b["inconsistency"].mean()),
            "score_peak_mean": 0.5 * (info_f["score_peak"].mean() + info_b["score_peak"].mean()),
            "delta_corr_norm_mean": 0.5 * (info_f["delta_corr_norm"].mean() + info_b["delta_corr_norm"].mean()),
            "state_change_norm_mean": 0.5 * (info_f["state_change_norm"].mean() + info_b["state_change_norm"].mean()),
        }

    def forward(
        self,
        F_in: torch.Tensor,
        h_f_init: Optional[torch.Tensor] = None,
        h_b_init: Optional[torch.Tensor] = None,
        score_peak: Optional[torch.Tensor] = None,
        return_state_info: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        x = self.norm(F_in)
        Fx = self.x_proj(x)
        Fz = self.z_proj(x)

        Ff_in = self._conv1d_token(Fx, self.conv_f)
        Fb_in = self._conv1d_token(temporal_causal_flip(Fx), self.conv_b)

        Ff, h_f_last = self.sasm_f(Ff_in, h_f_init)
        Fb, h_b_last = self.sasm_b(Fb_in, h_b_init)
        Fb = temporal_causal_flip(Fb)

        gate = torch.sigmoid(Fz)
        out = self.out_proj(Ff * gate + Fb * gate)
        out = out + F_in

        h_f_corr, info_f = self.state_updater_f(
            prev_state=h_f_init,
            new_state=h_f_last,
            token_feat=Ff,
            score_peak=score_peak,
        )
        h_b_corr, info_b = self.state_updater_b(
            prev_state=h_b_init,
            new_state=h_b_last,
            token_feat=Fb,
            score_peak=score_peak,
        )

        state_info = self._summarize_branch_info(info_f, info_b) if return_state_info else {}
        return out, h_f_corr, h_b_corr, state_info


if __name__ == "__main__":
    m = SASMBlock(dim=384, n_state=16)
    x = torch.randn(2, 128, 384)
    score_peak = torch.tensor([[0.90], [0.35]])
    y, hf, hb, info = m(x, score_peak=score_peak)
    print("[sasm_block.py] input:", x.shape)
    print("[sasm_block.py] output:", y.shape)
    print("[sasm_block.py] hf:", hf.shape)
    print("[sasm_block.py] hb:", hb.shape)
    print("[sasm_block.py] reliability_mean:", float(info["reliability_mean"]))