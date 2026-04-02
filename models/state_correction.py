from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


class ReliabilityHead(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: Optional[int] = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or state_dim
        mid_dim = hidden_dim // 2 if hidden_dim >= 2 else 1

        in_dim = state_dim * 3 + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        prev_state_summary: torch.Tensor,
        new_state_summary: torch.Tensor,
        token_feat_summary: torch.Tensor,
        score_peak: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat(
            [prev_state_summary, new_state_summary, token_feat_summary, score_peak],
            dim=-1,
        )
        return self.net(x)


class InconsistencyMeasure(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self,
        prev_state: torch.Tensor,
        new_state: torch.Tensor,
        feature_axis: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        diff = new_state - prev_state

        if diff.dim() == 2:
            inc_map = diff.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
            inc_score = inc_map
            return inc_map, inc_score

        reduce_dim = feature_axis
        inc_map = diff.pow(2).mean(dim=reduce_dim).add(self.eps).sqrt()
        inc_score = inc_map.reshape(inc_map.shape[0], -1).mean(dim=1, keepdim=True)
        return inc_map, inc_score


class StateCorrectionNet(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: Optional[int] = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or state_dim

        in_dim = state_dim * 3 + 2
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, state_dim),
        )

    def forward(
        self,
        prev_state_summary: torch.Tensor,
        new_state_summary: torch.Tensor,
        token_feat_summary: torch.Tensor,
        inconsistency_score: torch.Tensor,
        score_peak: torch.Tensor,
        target_shape: torch.Size,
        feature_axis: int,
    ) -> torch.Tensor:
        x = torch.cat(
            [
                prev_state_summary,
                new_state_summary,
                token_feat_summary,
                inconsistency_score,
                score_peak,
            ],
            dim=-1,
        )  # [B, 3C+2]

        delta_base = self.mlp(x)  # [B, C]

        if len(target_shape) == 2:
            return delta_base

        # target_shape 예:
        # [B, C, N] -> feature_axis=1
        # [B, N, C] -> feature_axis=2
        view_shape = []
        for axis, size in enumerate(target_shape):
            if axis == 0:
                view_shape.append(target_shape[0])
            elif axis == feature_axis:
                view_shape.append(target_shape[feature_axis])
            else:
                view_shape.append(1)

        delta_corr = delta_base.view(*view_shape).expand(*target_shape)
        return delta_corr


class ReliabilityAwareStateUpdater(nn.Module):
    """
    Update rule:
        h_t = h_prev + r * (new_state - h_prev) + delta_corr
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: Optional[int] = None,
        detach_prev_state: bool = False,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim or state_dim
        self.detach_prev_state = detach_prev_state

        self.reliability_head = ReliabilityHead(state_dim=state_dim, hidden_dim=self.hidden_dim)
        self.inconsistency_measure = InconsistencyMeasure()
        self.correction_net = StateCorrectionNet(state_dim=state_dim, hidden_dim=self.hidden_dim)

    def _find_feature_axis(self, x: torch.Tensor) -> int:
        """
        Find which axis corresponds to state_dim.
        Supports common shapes:
            [B, C]
            [B, C, N]
            [B, N, C]
        """
        if x.dim() == 2:
            if x.shape[1] != self.state_dim:
                raise ValueError(
                    f"2D state expected shape [B, {self.state_dim}], got {tuple(x.shape)}"
                )
            return 1

        candidate_axes = [i for i in range(1, x.dim()) if x.shape[i] == self.state_dim]
        if len(candidate_axes) == 0:
            raise ValueError(
                f"Cannot find feature axis with state_dim={self.state_dim} in shape {tuple(x.shape)}"
            )

        # prefer last axis if it matches, else first matching axis
        if x.shape[-1] == self.state_dim:
            return x.dim() - 1
        return candidate_axes[0]

    def _summary(self, x: torch.Tensor, feature_axis: int) -> torch.Tensor:
        """
        Reduce tensor to [B, C] where C=state_dim.
        """
        if x.dim() == 2:
            return x

        reduce_axes = [i for i in range(1, x.dim()) if i != feature_axis]
        if len(reduce_axes) == 0:
            return x

        out = x
        # reduce higher dims first to keep axis indexing stable
        for ax in sorted(reduce_axes, reverse=True):
            out = out.mean(dim=ax)

        # after reduction, shape should be [B, C]
        if out.dim() != 2 or out.shape[1] != self.state_dim:
            raise ValueError(
                f"Summary failed: expected [B, {self.state_dim}], got {tuple(out.shape)}"
            )
        return out

    def _match_prev_state(
        self,
        prev_state: Optional[torch.Tensor],
        new_state: torch.Tensor,
    ) -> torch.Tensor:
        if prev_state is None:
            prev_state = torch.zeros_like(new_state)
        else:
            if prev_state.shape != new_state.shape:
                raise ValueError(
                    f"prev_state shape {tuple(prev_state.shape)} does not match "
                    f"new_state shape {tuple(new_state.shape)}"
                )

        if self.detach_prev_state:
            prev_state = prev_state.detach()

        return prev_state

    def _match_score_peak(
        self,
        score_peak: Optional[torch.Tensor],
        ref_tensor: torch.Tensor,
    ) -> torch.Tensor:
        b = ref_tensor.shape[0]
        device = ref_tensor.device
        dtype = ref_tensor.dtype

        if score_peak is None:
            return torch.ones(b, 1, device=device, dtype=dtype)

        if not isinstance(score_peak, torch.Tensor):
            score_peak = torch.tensor(score_peak, device=device, dtype=dtype)

        score_peak = score_peak.to(device=device, dtype=dtype)

        if score_peak.dim() == 1:
            if score_peak.shape[0] != b:
                raise ValueError(f"score_peak batch mismatch: got {score_peak.shape[0]}, expected {b}")
            return score_peak.unsqueeze(-1)

        if score_peak.dim() == 2:
            if score_peak.shape[0] != b:
                raise ValueError(f"score_peak batch mismatch: got {score_peak.shape[0]}, expected {b}")
            if score_peak.shape[1] == 1:
                return score_peak
            return score_peak.max(dim=1, keepdim=True)[0]

        if score_peak.shape[0] != b:
            raise ValueError(f"score_peak batch mismatch: got {score_peak.shape[0]}, expected {b}")

        flat = score_peak.reshape(b, -1)
        return flat.max(dim=1, keepdim=True)[0]

    def _broadcast_reliability(
        self,
        reliability: torch.Tensor,
        target_shape: torch.Size,
    ) -> torch.Tensor:
        if len(target_shape) == 2:
            return reliability.expand(target_shape[0], target_shape[1])

        expand_shape = [target_shape[0]] + [1] * (len(target_shape) - 1)
        return reliability.view(*expand_shape).expand(*target_shape)

    def _tensor_norm_per_batch(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(x.shape[0], -1)
        return flat.norm(dim=1, keepdim=True)

    def forward(
        self,
        prev_state: Optional[torch.Tensor],
        new_state: torch.Tensor,
        token_feat: torch.Tensor,
        score_peak: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        prev_state = self._match_prev_state(prev_state, new_state)

        state_feature_axis = self._find_feature_axis(new_state)
        token_feature_axis = self._find_feature_axis(token_feat) if token_feat.shape[-1] != self.state_dim else token_feat.dim() - 1

        prev_state_summary = self._summary(prev_state, state_feature_axis)
        new_state_summary = self._summary(new_state, state_feature_axis)
        token_feat_summary = self._summary(token_feat, token_feature_axis)
        score_peak = self._match_score_peak(score_peak, new_state)

        inconsistency_map, inconsistency_score = self.inconsistency_measure(
            prev_state=prev_state,
            new_state=new_state,
            feature_axis=state_feature_axis,
        )

        reliability = self.reliability_head(
            prev_state_summary=prev_state_summary,
            new_state_summary=new_state_summary,
            token_feat_summary=token_feat_summary,
            score_peak=score_peak,
        )

        delta_corr = self.correction_net(
            prev_state_summary=prev_state_summary,
            new_state_summary=new_state_summary,
            token_feat_summary=token_feat_summary,
            inconsistency_score=inconsistency_score,
            score_peak=score_peak,
            target_shape=new_state.shape,
            feature_axis=state_feature_axis,
        )

        reliability_full = self._broadcast_reliability(reliability, new_state.shape)
        corrected_state = prev_state + reliability_full * (new_state - prev_state) + delta_corr

        info: Dict[str, Any] = {
            "reliability": reliability,
            "inconsistency": inconsistency_score,
            "inconsistency_map": inconsistency_map,
            "delta_corr": delta_corr,
            "delta_corr_norm": self._tensor_norm_per_batch(delta_corr),
            "state_change_norm": self._tensor_norm_per_batch(new_state - prev_state),
            "score_peak": score_peak,
        }

        return corrected_state, info


if __name__ == "__main__":
    torch.manual_seed(0)

    updater = ReliabilityAwareStateUpdater(state_dim=384, hidden_dim=384)

    # case 1: [B, C]
    prev_state = torch.randn(2, 384)
    new_state = torch.randn(2, 384)
    token_feat = torch.randn(2, 128, 384)
    score_peak = torch.tensor([[0.92], [0.37]])

    corrected_state, info = updater(prev_state, new_state, token_feat, score_peak=score_peak)

    print("=== Case 1: [B, C] ===")
    print("prev_state       :", prev_state.shape)
    print("new_state        :", new_state.shape)
    print("token_feat       :", token_feat.shape)
    print("score_peak       :", score_peak.shape)
    print("corrected_state  :", corrected_state.shape)
    print("reliability      :", info["reliability"].shape)
    print("inconsistency    :", info["inconsistency"].shape)
    print("delta_corr_norm  :", info["delta_corr_norm"].shape)

    # case 2: [B, C, N]
    prev_state_3d = torch.randn(2, 384, 16)
    new_state_3d = torch.randn(2, 384, 16)
    corrected_state_3d, info_3d = updater(
        prev_state_3d,
        new_state_3d,
        token_feat,
        score_peak=score_peak,
    )

    print("\n=== Case 2: [B, C, N] ===")
    print("prev_state       :", prev_state_3d.shape)
    print("new_state        :", new_state_3d.shape)
    print("corrected_state  :", corrected_state_3d.shape)
    print("reliability      :", info_3d["reliability"].shape)
    print("inconsistency    :", info_3d["inconsistency"].shape)
    print("delta_corr_norm  :", info_3d["delta_corr_norm"].shape)
    print("score_peak_used  :", info_3d["score_peak"].shape)

    # case 3: [B, N, C]
    prev_state_3d_bnc = torch.randn(2, 16, 384)
    new_state_3d_bnc = torch.randn(2, 16, 384)
    corrected_state_3d_bnc, info_3d_bnc = updater(
        prev_state_3d_bnc,
        new_state_3d_bnc,
        token_feat,
        score_peak=score_peak,
    )

    print("\n=== Case 3: [B, N, C] ===")
    print("prev_state       :", prev_state_3d_bnc.shape)
    print("new_state        :", new_state_3d_bnc.shape)
    print("corrected_state  :", corrected_state_3d_bnc.shape)
    print("reliability      :", info_3d_bnc["reliability"].shape)
    print("inconsistency    :", info_3d_bnc["inconsistency"].shape)
    print("delta_corr_norm  :", info_3d_bnc["delta_corr_norm"].shape)