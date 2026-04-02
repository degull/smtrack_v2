from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SASM(nn.Module):
    """
    식 (6)~(9)에 대응하는 재현용 PyTorch baseline.
    입력: F [B, L, D]
    초기 hidden state: h_init [B, D, N]
    출력: F_out [B, L, D], h_last [B, D, N]
    """

    def __init__(self, dim: int, n_state: int = 16) -> None:
        super().__init__()
        self.dim = dim
        self.n_state = n_state

        self.linear_s = nn.Linear(dim, n_state)
        self.linear_c = nn.Linear(dim, dim)

        self.B_proj = nn.Linear(dim, n_state)
        self.C_proj = nn.Linear(dim, n_state)

        # A를 안정적으로 만들기 위해 음수 방향으로 파라미터화
        self.A_log = nn.Parameter(torch.zeros(dim, n_state))

        self.out_proj = nn.Linear(dim, dim)

        self.down = nn.Linear(n_state, max(1, n_state // 4))
        self.up = nn.Linear(max(1, n_state // 4), n_state)

    def forward(
        self,
        F_in: torch.Tensor,
        h_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = F_in.shape
        N = self.n_state
        device = F_in.device
        dtype = F_in.dtype

        if h_init is None:
            h = torch.zeros(B, D, N, device=device, dtype=dtype)
        else:
            h = h_init

        delta_state = self.linear_s(F_in)   # [B, L, N]
        delta_channel = self.linear_c(F_in) # [B, L, D]

        B_t = self.B_proj(F_in)             # [B, L, N]
        C_t = self.C_proj(F_in)             # [B, L, N]

        A = -torch.exp(self.A_log)          # [D, N]

        outs = []
        for t in range(L):
            ds = delta_state[:, t, :].unsqueeze(1)   # [B, 1, N]
            dc = delta_channel[:, t, :].unsqueeze(-1)  # [B, D, 1]
            delta = F.softplus(ds + dc)              # [B, D, N]

            a_bar = torch.exp(delta * A.unsqueeze(0))   # [B, D, N]
            b_bar = delta * B_t[:, t, :].unsqueeze(1)   # [B, D, N]

            x_t = F_in[:, t, :].unsqueeze(-1)           # [B, D, 1]
            h = a_bar * h + b_bar * x_t

            # hidden state interaction
            h = self.up(self.down(h))

            c_t = C_t[:, t, :].unsqueeze(1)             # [B, 1, N]
            y_t = (h * c_t).sum(dim=-1)                 # [B, D]
            outs.append(y_t)

        y = torch.stack(outs, dim=1)                    # [B, L, D]
        y = self.out_proj(y)
        return y, h


if __name__ == "__main__":
    m = SASM(dim=384, n_state=16)
    x = torch.randn(2, 64, 384)
    h0 = torch.randn(2, 384, 16)
    y, h = m(x, h0)
    print("[sasm.py] input:", x.shape)
    print("[sasm.py] output:", y.shape)
    print("[sasm.py] h_last:", h.shape)