from __future__ import annotations

from typing import Iterable
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.kernels_spectral import SpectralMaternS2


def sphere_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def sphere_project_tangent(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return v - (x * v).sum(dim=-1, keepdim=True) * x


def sphere_log(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Log_x(y) on the unit sphere S^2.
    x, y: [..., 3], assumed normalized.
    returns tangent vectors in T_x S^2 with shape [..., 3].
    """
    x = sphere_normalize(x, eps)
    y = sphere_normalize(y, eps)
    dot = (x * y).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(dot)
    u = y - dot * x
    u_norm = u.norm(dim=-1, keepdim=True)

    small = theta < 1e-5
    scale = theta / u_norm.clamp_min(eps)
    out = scale * u
    out = torch.where(small, sphere_project_tangent(x, y - x), out)
    return sphere_project_tangent(x, out)


def pairwise_sphere_log(
    x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """
    x: [B, 3], y: [N, 3]
    returns: [B, N, 3], where entry [i,j] = Log_{x_i}(y_j)
    """
    x = sphere_normalize(x, eps)
    y = sphere_normalize(y, eps)
    dot = (x @ y.T).clamp(-1.0 + 1e-7, 1.0 - 1e-7)  # [B, N]
    theta = torch.acos(dot)  # [B, N]
    u = y.unsqueeze(0) - dot.unsqueeze(-1) * x.unsqueeze(1)  # [B, N, 3]
    u_norm = u.norm(dim=-1, keepdim=True)

    scale = theta.unsqueeze(-1) / u_norm.clamp_min(eps)
    out = scale * u

    small = theta.unsqueeze(-1) < 1e-5
    first_order = sphere_project_tangent(
        x.unsqueeze(1), y.unsqueeze(0) - x.unsqueeze(1)
    )
    out = torch.where(small, first_order, out)
    return sphere_project_tangent(x.unsqueeze(1), out)


def sphere_exp(x: torch.Tensor, v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Exp_x(v) on the unit sphere S^2.
    x: [..., 3], normalized.
    v: [..., 3], tangent at x.
    returns: [..., 3] on the sphere.
    """
    x = sphere_normalize(x, eps)
    v = sphere_project_tangent(x, v)
    v_norm = v.norm(dim=-1, keepdim=True)
    direction = v / v_norm.clamp_min(eps)

    out = torch.cos(v_norm) * x + torch.sin(v_norm) * direction
    approx = sphere_normalize(x + v, eps)
    out = torch.where(v_norm < 1e-5, approx, out)
    return sphere_normalize(out, eps)


def pairwise_geodesic_distance(
    x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    x = sphere_normalize(x, eps)
    y = sphere_normalize(y, eps)
    dot = (x @ y.T).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    return torch.acos(dot)


class SphereDrift(nn.Module):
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
        kernel_type: str = "gaussian",
        matern_nu: float = 1.5,
        matern_kappa: float = 1.0,
        matern_Lmax: int = 50,
    ):
        super().__init__()
        self.net = backbone
        self.dim_noise = dim_noise
        self.device = device
        self.temp = float(temp)
        self.max_step = float(max_step)
        self.ignore_self_neg = ignore_self_neg
        self.use_grad_form = use_grad_form
        self.kernel_type = kernel_type
        self.eps = eps

        if kernel_type == "matern_spectral":
            if not use_grad_form:
                raise ValueError(
                    "matern_spectral kernel only supports use_grad_form=True; "
                    "the spectral kernel has no displacement form."
                )
            self.spectral_kernel = SpectralMaternS2(
                nu=matern_nu,
                kappa=matern_kappa,
                sigma2=1.0,
                Lmax=matern_Lmax,
                eps=1e-7,
            )
        else:
            self.spectral_kernel = None

    def sample(self, batch_size: int, mode: str = "train", device=None):
        device = device or self.device
        z = torch.randn(batch_size, self.dim_noise, device=device)
        x = self.net(z)
        return sphere_normalize(x, self.eps)

    def _compute_V_spectral(
        self,
        X: torch.Tensor,
        X_pos: torch.Tensor,
        X_neg: torch.Tensor,
    ):
        """
        Kernel-gradient drift for the spectral Matern kernel on S^2.

        Uses the closed-form ambient gradient grad_x k(x,y) = (sum_l w_l P_l'(x.y)) y,
        then projects to T_x S^2.
        """
        X = sphere_normalize(X, self.eps)
        X_pos = sphere_normalize(X_pos, self.eps)
        X_neg = sphere_normalize(X_neg, self.eps)

        k_pos = self.spectral_kernel.k_pairwise(X, X_pos)  # [B, B]
        k_neg = self.spectral_kernel.k_pairwise(X, X_neg)  # [B, B]
        grad_k_pos = self.spectral_kernel.grad_x_pairwise(X, X_pos)  # [B, B, 3]
        grad_k_neg = self.spectral_kernel.grad_x_pairwise(X, X_neg)  # [B, B, 3]

        if self.ignore_self_neg and X.shape[0] == X_neg.shape[0]:
            eye = torch.eye(X.shape[0], device=X.device, dtype=torch.bool)
            k_neg = k_neg.masked_fill(eye, 0.0)
            grad_k_neg = grad_k_neg.masked_fill(eye.unsqueeze(-1), 0.0)

        V_pos = grad_k_pos.sum(dim=1) / k_pos.sum(dim=1, keepdim=True).clamp_min(self.eps)
        V_neg = grad_k_neg.sum(dim=1) / k_neg.sum(dim=1, keepdim=True).clamp_min(self.eps)

        V = V_pos - V_neg
        V = sphere_project_tangent(X, V)

        dist_pos = pairwise_geodesic_distance(X, X_pos, self.eps)
        dist_neg = pairwise_geodesic_distance(X, X_neg, self.eps)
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

    def compute_V(
        self,
        X: torch.Tensor,
        X_pos: torch.Tensor,
        X_neg: torch.Tensor,
        sigma: float,
    ) -> torch.Tensor:
        if self.kernel_type == "matern_spectral":
            return self._compute_V_spectral(X, X_pos, X_neg)

        dist_pos = pairwise_geodesic_distance(X, X_pos, self.eps)  # [B, B]
        dist_neg = pairwise_geodesic_distance(X, X_neg, self.eps)  # [B, B]

        if self.kernel_type == "gaussian":
            k_pos = torch.exp(-0.5 * (dist_pos / sigma) ** 2)
            k_neg = torch.exp(-0.5 * (dist_neg / sigma) ** 2)
        elif self.kernel_type == "laplace":
            k_pos = torch.exp(-(dist_pos / sigma))
            k_neg = torch.exp(-(dist_neg / sigma))

        if self.ignore_self_neg and X.shape[0] == X_neg.shape[0]:
            eye = torch.eye(X.shape[0], device=X.device, dtype=torch.bool)
            k_neg = k_neg.masked_fill(eye, 0.0)

        if self.use_grad_form:
            log_pos = pairwise_sphere_log(X, X_pos, self.eps)  # [B, B, 3]
            log_neg = pairwise_sphere_log(X, X_neg, self.eps)  # [B, B, 3]
            inv_dist_pos = 1.0 / dist_pos.clamp_min(self.eps)
            inv_dist_neg = 1.0 / dist_neg.clamp_min(self.eps)

            if self.kernel_type == "gaussian":
                grad_k_pos = k_pos.unsqueeze(-1) * log_pos / (sigma**2)
                grad_k_neg = k_neg.unsqueeze(-1) * log_neg / (sigma**2)
            elif self.kernel_type == "laplace":
                grad_k_pos = (
                    k_pos.unsqueeze(-1) * log_pos * inv_dist_pos.unsqueeze(-1) / sigma
                )
                grad_k_neg = (
                    k_neg.unsqueeze(-1) * log_neg * inv_dist_neg.unsqueeze(-1) / sigma
                )
            V_pos = grad_k_pos.sum(dim=1) / k_pos.sum(dim=1, keepdim=True).clamp_min(
                self.eps
            )
            V_neg = grad_k_neg.sum(dim=1) / k_neg.sum(dim=1, keepdim=True).clamp_min(
                self.eps
            )
        else:
            log_pos = pairwise_sphere_log(X, X_pos, self.eps)  # [B, B, 3]
            log_neg = pairwise_sphere_log(X, X_neg, self.eps)  # [B, B, 3]

            V_pos = (k_pos.unsqueeze(-1) * log_pos).sum(dim=1) / k_pos.sum(
                dim=1, keepdim=True
            ).clamp_min(self.eps)
            V_neg = (k_neg.unsqueeze(-1) * log_neg).sum(dim=1) / k_neg.sum(
                dim=1, keepdim=True
            ).clamp_min(self.eps)

        V = V_pos - V_neg
        V = sphere_project_tangent(X, V)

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
            X_tgt = sphere_exp(X, V, self.eps)

        residual = sphere_log(X, X_tgt, self.eps)
        loss = residual.pow(2).sum(dim=-1).mean()
        return loss, stats
