import torch
import torch.nn as nn


class GaussianFocalLoss(nn.Module):
    def __init__(self, alpha: float = 2.0, beta: float = 4.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.clamp(self.eps, 1.0 - self.eps)
        pos_inds = (target >= 0.999).float()
        neg_inds = (target < 0.999).float()

        pos_loss = -torch.log(pred) * torch.pow(1 - pred, self.alpha) * pos_inds
        neg_weight = torch.pow(1 - target, self.beta)
        neg_loss = -torch.log(1 - pred) * torch.pow(pred, self.alpha) * neg_weight * neg_inds

        num_pos = pos_inds.sum().clamp(min=1.0)
        return (pos_loss.sum() + neg_loss.sum()) / num_pos


if __name__ == "__main__":
    loss_fn = GaussianFocalLoss()
    pred = torch.sigmoid(torch.randn(2, 1, 16, 16))
    target = torch.zeros(2, 1, 16, 16)
    target[:, :, 8, 8] = 1.0
    loss = loss_fn(pred, target)
    print("[focal.py] focal loss:", float(loss))