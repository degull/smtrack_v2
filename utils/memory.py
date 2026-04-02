from typing import Any, Dict, List, Tuple

import torch


class HiddenStateMemory:
    def __init__(self, max_size: int = 50, sample_size: int = 10) -> None:
        self.max_size = max_size
        self.sample_size = sample_size
        self.frames: List[int] = []
        self.states: List[Dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self.states)

    def append(self, frame_idx: int, state_dict: Dict[str, Any]) -> None:
        if "hf" not in state_dict or "hb" not in state_dict:
            raise KeyError("state_dict must contain 'hf' and 'hb'.")

        self.frames.append(frame_idx)
        self.states.append(state_dict)

        if len(self.states) > self.max_size:
            self._discard_closest()

    def _discard_closest(self) -> None:
        if len(self.frames) <= 1:
            return

        min_gap = 10**9
        remove_idx = 0
        for i in range(len(self.frames) - 1):
            gap = self.frames[i + 1] - self.frames[i]
            if gap < min_gap:
                min_gap = gap
                remove_idx = i

        del self.frames[remove_idx]
        del self.states[remove_idx]

    def _select_states(self) -> Tuple[List[int], List[Dict[str, Any]]]:
        assert len(self.states) > 0, "memory is empty"

        if len(self.states) <= self.sample_size:
            idxs = list(range(len(self.states)))
            return idxs, self.states

        idxs = []
        n = len(self.states)
        k = self.sample_size
        for i in range(k):
            idx = int((i * (n - 1)) / max(k - 1, 1))
            idxs.append(idx)

        return idxs, [self.states[i] for i in idxs]

    def sample_average(self) -> Dict[str, Any]:
        idxs, selected = self._select_states()

        num_blocks = len(selected[0]["hf"])
        avg_hf = []
        avg_hb = []

        for b in range(num_blocks):
            hf_stack = torch.stack([s["hf"][b] for s in selected], dim=0)
            hb_stack = torch.stack([s["hb"][b] for s in selected], dim=0)
            avg_hf.append(hf_stack.mean(dim=0))
            avg_hb.append(hb_stack.mean(dim=0))

        result: Dict[str, Any] = {
            "hf": avg_hf,
            "hb": avg_hb,
            "frame_indices": [self.frames[i] for i in idxs],
        }

        score_peaks = [s["score_peak"] for s in selected if "score_peak" in s and s["score_peak"] is not None]
        if len(score_peaks) > 0:
            score_peak_stack = torch.stack(score_peaks, dim=0)
            result["score_peak"] = score_peak_stack.mean(dim=0)

        state_metrics_history = [s["state_metrics"] for s in selected if "state_metrics" in s]
        if len(state_metrics_history) > 0:
            result["state_metrics_history"] = state_metrics_history

        return result