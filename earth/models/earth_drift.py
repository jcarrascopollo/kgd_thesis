from __future__ import annotations

from typing import Iterable
import torch
import torch.nn as nn
import torch.nn.functional as F


def sphere_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


class EuclideanDrift(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        dim_noise: int = 3,
        device: str | torch.device = "cpu",
        *,
        temp: float = 0.35,
        max_step: float = 1.0,
        ignore_self_neg: bool = True,
        eps: float = 1e-8,
        use_grad_form: bool = False,
        kernel_type: str = "gaussian",  # "gaussian" or "laplace"
    ):
        super().__init__()
        self.net = backbone
        self.dim_noise = dim_noise
        self.device = device
        self.temp = float(temp)
        self.max_step = float(max_step)
        self.ignore_self_neg = ignore_self_neg
        self.eps = eps
        self.use_grad_form = use_grad_form
        self.kernel_type = kernel_type

    def sample(self, batch_size: int, mode: str = "train", device=None):
        device = device or self.device
        z = torch.randn(batch_size, self.dim_noise, device=device)
        x = self.net(z)
        if mode == "sample":
            return sphere_normalize(x, self.eps)
        return x

    def compute_V(
        self,
        X: torch.Tensor,
        X_pos: torch.Tensor,
        X_neg: torch.Tensor,
        sigma: float,
    ) -> torch.Tensor:
        dist_pos = torch.cdist(X, X_pos)  # [B, B]
        dist_neg = torch.cdist(X, X_neg)  # [B, B]

        if self.kernel_type == "gaussian":
            k_pos = torch.exp(-0.5 * (dist_pos / sigma) ** 2)
            k_neg = torch.exp(-0.5 * (dist_neg / sigma) ** 2)
        elif self.kernel_type == "laplace":
            k_pos = torch.exp(-(dist_pos / sigma))
            k_neg = torch.exp(-(dist_neg / sigma))
        else:
            raise ValueError(f"Unknown kernel_type: {self.kernel_type}")

        if self.ignore_self_neg and X.shape[0] == X_neg.shape[0]:
            eye = torch.eye(X.shape[0], device=X.device, dtype=torch.bool)
            k_neg = k_neg.masked_fill(eye, 0.0)

        diff_pos = X_pos.unsqueeze(0) - X.unsqueeze(1)  # [B, B, D]
        diff_neg = X_neg.unsqueeze(0) - X.unsqueeze(1)  # [B, B, D]

        if self.use_grad_form:
            if self.kernel_type == "gaussian":
                grad_k_pos = k_pos.unsqueeze(-1) * diff_pos / (sigma**2)
                grad_k_neg = k_neg.unsqueeze(-1) * diff_neg / (sigma**2)

            elif self.kernel_type == "laplace":
                inv_dist_pos = 1.0 / dist_pos.clamp_min(self.eps)

                if self.ignore_self_neg and X.shape[0] == X_neg.shape[0]:
                    eye = torch.eye(X.shape[0], device=X.device, dtype=torch.bool)
                    dist_neg_safe = dist_neg.masked_fill(eye, 1.0)
                else:
                    dist_neg_safe = dist_neg

                inv_dist_neg = 1.0 / dist_neg_safe.clamp_min(self.eps)

                grad_k_pos = (
                    k_pos.unsqueeze(-1) * diff_pos * inv_dist_pos.unsqueeze(-1) / sigma
                )
                grad_k_neg = (
                    k_neg.unsqueeze(-1) * diff_neg * inv_dist_neg.unsqueeze(-1) / sigma
                )

            V_pos = grad_k_pos.sum(dim=1) / k_pos.sum(dim=1, keepdim=True).clamp_min(
                self.eps
            )
            V_neg = grad_k_neg.sum(dim=1) / k_neg.sum(dim=1, keepdim=True).clamp_min(
                self.eps
            )
        else:
            V_pos = (k_pos.unsqueeze(-1) * diff_pos).sum(dim=1) / k_pos.sum(
                dim=1, keepdim=True
            ).clamp_min(self.eps)

            V_neg = (k_neg.unsqueeze(-1) * diff_neg).sum(dim=1) / k_neg.sum(
                dim=1, keepdim=True
            ).clamp_min(self.eps)

        V = V_pos - V_neg

        stats = {
            "dist_pos_mean": dist_pos.mean(),
            "dist_neg_mean": dist_neg.mean(),
            "k_pos_mean": k_pos.mean(),
            "k_neg_mean": k_neg.mean(),
            "V_pos_norm_mean": V_pos.norm(dim=-1).mean(),
            "V_neg_norm_mean": V_neg.norm(dim=-1).mean(),
            "V_norm_mean": V.norm(dim=-1).mean(),
        }
        return V, stats

    def get_loss(self, X_pos: torch.Tensor) -> torch.Tensor:
        X = self.sample(batch_size=X_pos.shape[0], mode="train", device=X_pos.device)
        X_neg = X

        with torch.no_grad():
            V, stats = self.compute_V(X, X_pos, X_neg, sigma=self.temp)
            V_norm = V.norm(dim=-1, keepdim=True)
            V = V * (self.max_step / V_norm.clamp_min(self.max_step))
            X_tgt = X + V

        stats["X_norm_mean"] = X.norm(dim=-1).mean()
        stats["X_tgt_norm_mean"] = X_tgt.norm(dim=-1).mean()

        residual = X - X_tgt
        loss = residual.pow(2).sum(dim=-1).mean()
        return loss, stats
