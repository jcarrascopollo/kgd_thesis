from __future__ import annotations

import math
import torch
import torch.nn as nn


def _legendre_stack(z: torch.Tensor, Lmax: int) -> torch.Tensor:
    """
    Compute P_ell(z) for ell = 0..Lmax using the three-term recurrence.

    z: arbitrary shape tensor with values in [-1, 1].
    returns: tensor of shape [Lmax+1, *z.shape] with P[ell] = P_ell(z).
    """
    P = z.new_empty((Lmax + 1,) + z.shape)
    P[0] = torch.ones_like(z)
    if Lmax >= 1:
        P[1] = z
    for ell in range(1, Lmax):
        P[ell + 1] = ((2 * ell + 1) * z * P[ell] - ell * P[ell - 1]) / (ell + 1)
    return P


def _legendre_derivative_stack(
    z: torch.Tensor, P: torch.Tensor, eps: float = 1e-7
) -> torch.Tensor:
    """
    Compute P_ell'(z) for ell = 0..Lmax using
        P_ell'(z) = ell * (z P_ell(z) - P_{ell-1}(z)) / (z^2 - 1).

    Endpoints z = ±1 use the analytic limit
        P_ell'(1)  = ell(ell+1)/2,
        P_ell'(-1) = (-1)^{ell+1} ell(ell+1)/2.
    """
    Lmax = P.shape[0] - 1
    dP = z.new_empty(P.shape)
    dP[0] = torch.zeros_like(z)

    z2m1 = z * z - 1.0
    near_endpoint = z2m1.abs() < eps
    safe_z2m1 = torch.where(
        near_endpoint, torch.full_like(z2m1, 1.0), z2m1
    )

    for ell in range(1, Lmax + 1):
        regular = ell * (z * P[ell] - P[ell - 1]) / safe_z2m1
        endpoint_pos = ell * (ell + 1) / 2.0
        endpoint_neg = ((-1) ** (ell + 1)) * ell * (ell + 1) / 2.0
        endpoint = torch.where(z > 0, torch.full_like(z, endpoint_pos),
                               torch.full_like(z, endpoint_neg))
        dP[ell] = torch.where(near_endpoint, endpoint, regular)
    return dP


class SpectralMaternS2(nn.Module):
    """
    Spectral Matern kernel on S^2 in spherical-harmonic / Legendre form.

    Per Eq. (10) of the paper, restricted to S^2 (d=2), the eigenvalues of
    -Delta_g are lambda_ell = ell(ell+1) and the per-ell projector contracts
    over harmonic order m to give the addition theorem
        sum_m phi_{ell,m}(x) phi_{ell,m}(y)
            = (2 ell + 1) / (4 pi) * P_ell(x . y).
    The truncated Matern kernel becomes
        k(x,y) = sum_{ell=0}^{Lmax} w_ell P_ell(x . y),
        w_ell  = (2 ell + 1) / (4 pi) * (kappa^2 + ell(ell+1))^{-(nu + 1)}.
    We also normalize so K(x, x) = sigma2: divide by Z = sum_ell w_ell.

    For nu = inf we use the heat-kernel weights
        w_ell = (2 ell + 1) / (4 pi) * exp(-kappa^2 * ell(ell+1) / 2).

    Provides batched k(X, Y) and ambient grad_X k(X, Y) (tangent projection
    is left to the caller, which already does it for the other kernels).
    """

    def __init__(
        self,
        nu: float = 1.5,
        kappa: float = 1.0,
        sigma2: float = 1.0,
        Lmax: int = 50,
        eps: float = 1e-7,
    ):
        super().__init__()
        self.nu = float(nu)
        self.kappa = float(kappa)
        self.sigma2 = float(sigma2)
        self.Lmax = int(Lmax)
        self.eps = float(eps)

        ells = torch.arange(self.Lmax + 1, dtype=torch.float64)
        lamb = ells * (ells + 1.0)
        coeff = (2.0 * ells + 1.0) / (4.0 * math.pi)
        if math.isinf(self.nu):
            log_w = -0.5 * (self.kappa ** 2) * lamb
            w = coeff * torch.exp(log_w)
        else:
            w = coeff * (self.kappa ** 2 + lamb) ** (-(self.nu + 1.0))
        Z = w.sum()
        w_normalized = self.sigma2 * w / Z
        self.register_buffer("weights", w_normalized.float())

    def _weights(self, ref: torch.Tensor) -> torch.Tensor:
        return self.weights.to(device=ref.device, dtype=ref.dtype)

    @torch.no_grad()
    def k_pairwise(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        X: [B, 3], Y: [N, 3], assumed unit-norm.
        returns: [B, N] with K_{ij} = k(X_i, Y_j).
        """
        out_dtype = X.dtype
        Xf, Yf = X.float(), Y.float()
        z = (Xf @ Yf.T).clamp(-1.0 + self.eps, 1.0 - self.eps)
        P = _legendre_stack(z, self.Lmax)  # [Lmax+1, B, N]
        w = self._weights(z)
        return torch.einsum("l,lbn->bn", w, P).to(out_dtype)

    @torch.no_grad()
    def grad_x_pairwise(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        Ambient gradient of k(x, y) wrt x.

        d/dx k(x, y) = (sum_ell w_ell P_ell'(x.y)) * y, since x.y is linear in x.
        Tangent projection at x is the caller's responsibility.

        X: [B, 3], Y: [N, 3].
        returns: [B, N, 3].
        """
        out_dtype = X.dtype
        Xf, Yf = X.float(), Y.float()
        z = (Xf @ Yf.T).clamp(-1.0 + self.eps, 1.0 - self.eps)
        P = _legendre_stack(z, self.Lmax)
        dP = _legendre_derivative_stack(z, P, eps=self.eps)
        w = self._weights(z)
        scalar = torch.einsum("l,lbn->bn", w, dP)  # [B, N]
        return (scalar.unsqueeze(-1) * Yf.unsqueeze(0)).to(out_dtype)  # [B, N, 3]
