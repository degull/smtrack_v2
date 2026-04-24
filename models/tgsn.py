from __future__ import annotations
import os
import sys
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)


def _build_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name in ["silu", "swish"]:
        return nn.SiLU(inplace=True)
    if name in ["identity", "none"]:
        return nn.Identity()
    raise ValueError(f"Unsupported activation: {name}")


def _box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """
    boxes: [..., 4] in normalized cxcywh
    returns: [..., 4] in normalized xyxy
    """
    cx, cy, w, h = boxes.unbind(dim=-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def _box_xyxy_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    return boxes


def _normalize_xyxy_if_needed(boxes_xyxy: torch.Tensor) -> torch.Tensor:
    return boxes_xyxy.clamp(0.0, 1.0)


def build_token_centers(grid_size: Tuple[int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Returns token centers in normalized [0,1] coordinates.
    Output: [N, 2] with columns (x, y)
    """
    gh, gw = grid_size
    ys = (torch.arange(gh, device=device, dtype=dtype) + 0.5) / float(gh)
    xs = (torch.arange(gw, device=device, dtype=dtype) + 0.5) / float(gw)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    centers = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    return centers  # [N,2]


def boxes_to_token_mask(
    boxes: torch.Tensor,
    grid_size: Tuple[int, int],
    box_format: str = "cxcywh",
) -> torch.Tensor:
    """
    boxes: [B,4] normalized
    returns: [B,N] float mask {0,1}
    """
    if boxes.dim() != 2 or boxes.size(-1) != 4:
        raise ValueError(f"boxes must be [B,4], got {list(boxes.shape)}")

    device = boxes.device
    dtype = boxes.dtype
    centers = build_token_centers(grid_size, device=device, dtype=dtype)  # [N,2]

    if box_format == "cxcywh":
        boxes_xyxy = _box_cxcywh_to_xyxy(boxes)
    elif box_format == "xyxy":
        boxes_xyxy = _box_xyxy_to_xyxy(boxes)
    else:
        raise ValueError(f"Unsupported box_format: {box_format}")

    boxes_xyxy = _normalize_xyxy_if_needed(boxes_xyxy)

    x = centers[:, 0].view(1, -1)  # [1,N]
    y = centers[:, 1].view(1, -1)  # [1,N]

    x1 = boxes_xyxy[:, 0:1]
    y1 = boxes_xyxy[:, 1:2]
    x2 = boxes_xyxy[:, 2:3]
    y2 = boxes_xyxy[:, 3:4]

    inside = (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    return inside.float()  # [B,N]


def masked_mean(tokens: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    tokens: [B,N,C]
    mask  : [B,N]
    returns [B,C]
    """
    if tokens.dim() != 3:
        raise ValueError(f"tokens must be [B,N,C], got {list(tokens.shape)}")
    if mask.dim() != 2:
        raise ValueError(f"mask must be [B,N], got {list(mask.shape)}")
    if tokens.shape[:2] != mask.shape:
        raise ValueError(f"Shape mismatch: tokens={list(tokens.shape)}, mask={list(mask.shape)}")

    w = mask.unsqueeze(-1)  # [B,N,1]
    denom = w.sum(dim=1).clamp_min(eps)
    return (tokens * w).sum(dim=1) / denom


class TGSN(nn.Module):
    """
    Template-Guided Semantic Neighboring
    ------------------------------------------------------------
    Tracking-aware verification version:

      1) Build GT-aware template prototype from template tokens
      2) Measure similarity between each search token and prototype
      3) Generate scalar semantic gate / logits
      4) Refine search token by:
             z_hat_j = z_j + gamma * g_j * phi(z_j)

    Key debug outputs:
      - template_token_mask
      - search_token_mask
      - gate_logits / gate
      - similarity
      - target vs bg gate statistics
      - target vs bg similarity statistics
    """

    def __init__(
        self,
        dim: int = 256,
        hidden_dim: Optional[int] = None,
        act_layer: str = "gelu",
        qkv_bias: bool = True,
        proj_drop: float = 0.0,
        box_format: str = "cxcywh",
        template_grid_size: Tuple[int, int] = (8, 8),
        search_grid_size: Tuple[int, int] = (16, 16),
        gamma_init: float = 0.01,
        use_gt_template_prototype: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")

        self.dim = dim
        self.hidden_dim = hidden_dim if hidden_dim is not None else dim
        self.box_format = box_format
        self.template_grid_size = tuple(template_grid_size)
        self.search_grid_size = tuple(search_grid_size)
        self.use_gt_template_prototype = bool(use_gt_template_prototype)
        self.eps = float(eps)

        self.template_norm = nn.LayerNorm(dim)
        self.search_norm = nn.LayerNorm(dim)

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.phi = nn.Sequential(
            nn.Linear(dim, self.hidden_dim, bias=True),
            _build_activation(act_layer),
            nn.Dropout(proj_drop),
            nn.Linear(self.hidden_dim, dim, bias=True),
        )

        # scalar semantic gate per token
        # start conservative: suppress most tokens first
        self.gate_bias = nn.Parameter(torch.tensor([-2.0], dtype=torch.float32))
        self.gamma = nn.Parameter(torch.ones(1) * float(gamma_init))
        self.out_drop = nn.Dropout(proj_drop)

    def _build_template_token_mask(
        self,
        template_tokens: torch.Tensor,
        template_bbox: Optional[torch.Tensor],
        template_grid_size: Optional[Tuple[int, int]],
    ) -> torch.Tensor:
        B, Nt, _ = template_tokens.shape
        grid = template_grid_size if template_grid_size is not None else self.template_grid_size

        if template_bbox is None:
            return torch.ones(B, Nt, device=template_tokens.device, dtype=template_tokens.dtype)

        mask = boxes_to_token_mask(template_bbox, grid_size=grid, box_format=self.box_format)
        if mask.shape[1] != Nt:
            raise ValueError(
                f"Template token count mismatch: expected Nt={Nt}, "
                f"got mask tokens={mask.shape[1]} from grid={grid}"
            )

        # fallback: if a bbox is too tiny and selects no token, use all tokens for that sample
        empty = (mask.sum(dim=1) < 0.5)
        if empty.any():
            mask = mask.clone()
            mask[empty] = 1.0
        return mask.to(dtype=template_tokens.dtype)

    def _build_search_token_mask(
        self,
        search_tokens: torch.Tensor,
        search_bbox: Optional[torch.Tensor],
        search_grid_size: Optional[Tuple[int, int]],
    ) -> Optional[torch.Tensor]:
        B, Ns, _ = search_tokens.shape
        grid = search_grid_size if search_grid_size is not None else self.search_grid_size

        if search_bbox is None:
            return None

        mask = boxes_to_token_mask(search_bbox, grid_size=grid, box_format=self.box_format)
        if mask.shape[1] != Ns:
            raise ValueError(
                f"Search token count mismatch: expected Ns={Ns}, "
                f"got mask tokens={mask.shape[1]} from grid={grid}"
            )
        return mask.to(dtype=search_tokens.dtype)

    @staticmethod
    def _masked_stats(x: torch.Tensor, mask: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x   : [B,N] or [B,N,1]
        mask: [B,N]
        returns (target_mean[B], bg_mean[B])
        """
        if x.dim() == 3 and x.size(-1) == 1:
            x = x.squeeze(-1)
        if x.dim() != 2:
            raise ValueError(f"x must be [B,N] or [B,N,1], got {list(x.shape)}")

        if mask is None:
            nan_like = torch.full((x.size(0),), float("nan"), device=x.device, dtype=x.dtype)
            return nan_like, nan_like

        target_mask = mask
        bg_mask = 1.0 - mask

        target_denom = target_mask.sum(dim=1).clamp_min(1.0)
        bg_denom = bg_mask.sum(dim=1).clamp_min(1.0)

        target_mean = (x * target_mask).sum(dim=1) / target_denom
        bg_mean = (x * bg_mask).sum(dim=1) / bg_denom
        return target_mean, bg_mean

    def forward(
        self,
        template_tokens: torch.Tensor,
        search_tokens: torch.Tensor,
        template_bbox: Optional[torch.Tensor] = None,   # [B,4], normalized
        search_bbox: Optional[torch.Tensor] = None,     # [B,4], normalized
        template_grid_size: Optional[Tuple[int, int]] = None,
        search_grid_size: Optional[Tuple[int, int]] = None,
        return_aux: bool = False,
    ):
        if template_tokens.dim() != 3:
            raise ValueError(
                f"template_tokens must be [B, Nt, C], got {list(template_tokens.shape)}"
            )
        if search_tokens.dim() != 3:
            raise ValueError(
                f"search_tokens must be [B, Ns, C], got {list(search_tokens.shape)}"
            )

        Bt, Nt, Ct = template_tokens.shape
        Bs, Ns, Cs = search_tokens.shape

        if Bt != Bs:
            raise ValueError(f"Batch mismatch: template={Bt}, search={Bs}")
        if Ct != self.dim or Cs != self.dim:
            raise ValueError(
                f"Channel mismatch: expected dim={self.dim}, got template={Ct}, search={Cs}"
            )

        z_t = self.template_norm(template_tokens)   # [B,Nt,C]
        z_s = self.search_norm(search_tokens)       # [B,Ns,C]

        template_token_mask = self._build_template_token_mask(
            template_tokens=z_t,
            template_bbox=template_bbox,
            template_grid_size=template_grid_size,
        )  # [B,Nt]

        search_token_mask = self._build_search_token_mask(
            search_tokens=z_s,
            search_bbox=search_bbox,
            search_grid_size=search_grid_size,
        )  # [B,Ns] or None

        # --------------------------------------------------
        # (1) GT-aware template prototype
        # --------------------------------------------------
        if self.use_gt_template_prototype:
            p_t = masked_mean(z_t, template_token_mask, eps=self.eps)  # [B,C]
            p_t = F.normalize(p_t, dim=-1)  # stronger prototype
            prototype_source = "gt_masked_mean_norm"
        else:
            p_t = z_t.mean(dim=1)  # [B,C]
            p_t = F.normalize(p_t, dim=-1)
            prototype_source = "full_mean_norm"

        # --------------------------------------------------
        # (2) Similarity-based scalar gate
        # cosine-like similarity:
        # q_j = normalize(W_q z_s^j)
        # k   = normalize(W_k p_t)
        # sim = q_j^T k
        # --------------------------------------------------
        q = F.normalize(self.q_proj(z_s), dim=-1)               # [B,Ns,C]
        k = F.normalize(self.k_proj(p_t), dim=-1).unsqueeze(1) # [B,1,C]

        sim = (q * k).sum(dim=-1, keepdim=True)                # [B,Ns,1], cosine-style
        gate_logits = sim + self.gate_bias                     # [B,Ns,1]
        gate = torch.sigmoid(gate_logits)                      # [B,Ns,1]

        # --------------------------------------------------
        # (3) Semantic refinement
        # z_hat_j = z_j + gamma * g_j * phi(z_j)
        # --------------------------------------------------
        phi_out = self.phi(z_s)                                # [B,Ns,C]
        phi_out = self.out_drop(phi_out)

        refined_search = search_tokens + self.gamma * gate * phi_out

        if not return_aux:
            return refined_search

        gate_target_mean, gate_bg_mean = self._masked_stats(gate, search_token_mask)
        sim_target_mean, sim_bg_mean = self._masked_stats(sim, search_token_mask)

        aux: Dict[str, torch.Tensor | str | Tuple[int, int]] = {
            "template_prototype": p_t,                    # [B,C]
            "template_token_mask": template_token_mask,   # [B,Nt]
            "search_token_mask": search_token_mask,       # [B,Ns] or None
            "similarity": sim,                            # [B,Ns,1]
            "gate_logits": gate_logits,                   # [B,Ns,1]
            "gate": gate,                                 # [B,Ns,1]
            "phi_out": phi_out,                           # [B,Ns,C]
            "gamma": self.gamma.detach(),
            "prototype_source": prototype_source,
            "template_grid_size": template_grid_size if template_grid_size is not None else self.template_grid_size,
            "search_grid_size": search_grid_size if search_grid_size is not None else self.search_grid_size,
            "gate_target_mean": gate_target_mean,         # [B]
            "gate_bg_mean": gate_bg_mean,                 # [B]
            "gate_separation": gate_target_mean - gate_bg_mean,  # [B]
            "sim_target_mean": sim_target_mean,           # [B]
            "sim_bg_mean": sim_bg_mean,                   # [B]
            "sim_separation": sim_target_mean - sim_bg_mean,      # [B]
            "template_mask_ratio": template_token_mask.mean(dim=1),  # [B]
            "search_mask_ratio": (
                search_token_mask.mean(dim=1) if search_token_mask is not None
                else torch.full((Bt,), float("nan"), device=search_tokens.device, dtype=search_tokens.dtype)
            ),
        }
        return refined_search, aux

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, hidden_dim={self.hidden_dim}, "
            f"box_format={self.box_format}, "
            f"template_grid_size={self.template_grid_size}, "
            f"search_grid_size={self.search_grid_size}, "
            f"use_gt_template_prototype={self.use_gt_template_prototype}"
        )


def build_tgsn_from_config(cfg) -> TGSN:
    hidden_dim = getattr(cfg.model, "tgsn_hidden_dim", cfg.model.embed_dim)

    patch_size = int(getattr(cfg.model, "patch_size", 16))
    template_size = int(getattr(cfg.model, "template_size", 128))
    search_size = int(getattr(cfg.model, "search_size", 256))

    template_grid = (template_size // patch_size, template_size // patch_size)
    search_grid = (search_size // patch_size, search_size // patch_size)

    return TGSN(
        dim=cfg.model.embed_dim,
        hidden_dim=hidden_dim,
        act_layer=getattr(cfg.model, "act_layer", "gelu"),
        qkv_bias=True,
        proj_drop=getattr(cfg.model, "drop_rate", 0.0),
        box_format=getattr(cfg.model, "tgsn_box_format", "cxcywh"),
        template_grid_size=template_grid,
        search_grid_size=search_grid,
        gamma_init=float(getattr(cfg.model, "tgsn_gamma_init", 0.01)),
        use_gt_template_prototype=bool(getattr(cfg.model, "use_gt_template_prototype", True)),
    )


if __name__ == "__main__":
    class DummyModelCfg:
        embed_dim = 256
        tgsn_hidden_dim = 256
        act_layer = "gelu"
        drop_rate = 0.0
        patch_size = 16
        template_size = 128
        search_size = 256
        tgsn_box_format = "cxcywh"
        tgsn_gamma_init = 0.01
        use_gt_template_prototype = True

    class DummyCfg:
        model = DummyModelCfg()

    cfg = DummyCfg()
    model = build_tgsn_from_config(cfg)

    B = 2
    template_tokens = torch.randn(B, 64, cfg.model.embed_dim)
    search_tokens = torch.randn(B, 256, cfg.model.embed_dim)

    template_bbox = torch.tensor([
        [0.5, 0.5, 0.4, 0.4],
        [0.5, 0.5, 0.3, 0.3],
    ], dtype=torch.float32)

    search_bbox = torch.tensor([
        [0.55, 0.52, 0.25, 0.25],
        [0.45, 0.48, 0.20, 0.20],
    ], dtype=torch.float32)

    refined, aux = model(
        template_tokens=template_tokens,
        search_tokens=search_tokens,
        template_bbox=template_bbox,
        search_bbox=search_bbox,
        return_aux=True,
    )

    print("=== TGSN Tracking-aware Test ===")
    print("template_tokens       :", template_tokens.shape)
    print("search_tokens         :", search_tokens.shape)
    print("refined_search        :", refined.shape)
    print("template_prototype    :", aux["template_prototype"].shape)
    print("template_token_mask   :", aux["template_token_mask"].shape)
    print("search_token_mask     :", None if aux["search_token_mask"] is None else aux["search_token_mask"].shape)
    print("similarity            :", aux["similarity"].shape)
    print("gate_logits           :", aux["gate_logits"].shape)
    print("gate                  :", aux["gate"].shape)
    print("phi_out               :", aux["phi_out"].shape)
    print("gamma                 :", aux["gamma"].shape)
    print("gate_target_mean      :", aux["gate_target_mean"])
    print("gate_bg_mean          :", aux["gate_bg_mean"])
    print("gate_separation       :", aux["gate_separation"])
    print("sim_target_mean       :", aux["sim_target_mean"])
    print("sim_bg_mean           :", aux["sim_bg_mean"])
    print("sim_separation        :", aux["sim_separation"])