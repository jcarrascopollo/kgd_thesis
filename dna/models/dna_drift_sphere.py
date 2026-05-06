from __future__ import annotations

from typing import Dict, Tuple, Iterable, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


ALPHABET_SIZE = 4  # A, C, G, T


def flatten(x: torch.Tensor) -> torch.Tensor:
    """
    x: [B, L, C]
    returns: [B, L*C]
    """
    return x.reshape(x.shape[0], -1)


def masked_row_softmax(
    log_w: torch.Tensor,  # [B, B]
    mask: torch.Tensor,   # [B, B] bool, True = keep
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Per-row softmax restricted to kept entries. Uses softmax with internal
    max-subtraction so it does not underflow when all log_w in a row are
    very negative. Rows with no kept entries return all-zero weights.
    """
    has_any = mask.any(dim=1, keepdim=True)
    masked = log_w.masked_fill(~mask, float("-inf"))
    safe = torch.where(has_any, masked, torch.zeros_like(masked))
    w = torch.softmax(safe, dim=1) * mask.to(log_w.dtype)
    return w / w.sum(dim=1, keepdim=True).clamp_min(eps)


def probs_to_sphere(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Map simplex probabilities to positive orthant of the sphere:
        phi(p) = sqrt(p)
    p: [B, L, 4], sum=1 along last dim
    returns x in S^3_+ at each position: [B, L, 4]
    """
    p = p.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
    x = torch.sqrt(p)
    return sphere_normalize(x, eps)


def sphere_to_probs(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Inverse map of phi on S^3_+:
        p_i = x_i^2
    x: [B, L, 4]
    returns probs: [B, L, 4]
    """
    x = sphere_normalize(x, eps).clamp_min(0.0)
    p = x.pow(2)
    return p / p.sum(dim=-1, keepdim=True).clamp_min(eps)


def sphere_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Normalize each position independently onto S^3.
    x: [..., L, 4]
    """
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def sphere_project_tangent(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Project v onto tangent space at x, positionwise.
    x, v: [..., L, 4]
    """
    return v - (x * v).sum(dim=-1, keepdim=True) * x


def sphere_log(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Positionwise sphere log map on S^3.

    x, y: [..., L, 4], each position normalized.
    returns: [..., L, 4], tangent at x
    """
    x = sphere_normalize(x, eps)
    y = sphere_normalize(y, eps)

    dot = (x * y).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(dot)  # [..., L, 1]

    u = y - dot * x
    u_norm = u.norm(dim=-1, keepdim=True)

    scale = theta / u_norm.clamp_min(eps)
    out = scale * u

    small = theta < 1e-5
    first_order = sphere_project_tangent(x, y - x)
    out = torch.where(small, first_order, out)
    return sphere_project_tangent(x, out)


def sphere_exp(x: torch.Tensor, v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Positionwise sphere exp map on S^3.

    x: [..., L, 4] normalized
    v: [..., L, 4] tangent at x
    returns: [..., L, 4] on sphere
    """
    x = sphere_normalize(x, eps)
    v = sphere_project_tangent(x, v)

    v_norm = v.norm(dim=-1, keepdim=True)
    direction = v / v_norm.clamp_min(eps)

    out = torch.cos(v_norm) * x + torch.sin(v_norm) * direction
    approx = sphere_normalize(x + v, eps)

    out = torch.where(v_norm < 1e-5, approx, out)
    return sphere_normalize(out, eps)


def pairwise_sphere_log(
    x: torch.Tensor,  # [B, L, 4]
    y: torch.Tensor,  # [N, L, 4]
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Product-manifold log map, computed positionwise.

    returns:
        [B, N, L, 4], where entry [i,j,:,:] = Log_{x_i}(y_j)
    """
    x = sphere_normalize(x, eps)
    y = sphere_normalize(y, eps)

    # dot[b, n, l] = <x[b,l], y[n,l]>
    dot = torch.einsum("blc,nlc->bnl", x, y).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(dot)  # [B, N, L]

    u = y.unsqueeze(0) - dot.unsqueeze(-1) * x.unsqueeze(1)  # [B, N, L, 4]
    u_norm = u.norm(dim=-1, keepdim=True)

    scale = theta.unsqueeze(-1) / u_norm.clamp_min(eps)
    out = scale * u

    small = theta.unsqueeze(-1) < 1e-5
    first_order = sphere_project_tangent(
        x.unsqueeze(1), y.unsqueeze(0) - x.unsqueeze(1)
    )
    out = torch.where(small, first_order, out)
    return sphere_project_tangent(x.unsqueeze(1), out)


def pairwise_product_geodesic_distance(
    x: torch.Tensor,  # [B, L, 4]
    y: torch.Tensor,  # [N, L, 4]
    eps: float = 1e-8,
    normalize_by_sqrt_L: bool = True,
) -> torch.Tensor:
    """
    Geodesic distance on the product manifold (S^3_+)^L:
        d(x,y)^2 = sum_l arccos(<x_l, y_l>)^2

    returns:
        [B, N]
    """
    x = sphere_normalize(x, eps)
    y = sphere_normalize(y, eps)

    dot = torch.einsum("blc,nlc->bnl", x, y).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(dot)  # [B, N, L]
    dist = torch.sqrt(theta.pow(2).sum(dim=-1).clamp_min(eps))  # [B, N]
    return dist, theta


def product_tangent_norm(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Product metric norm:
        ||v||_g^2 = sum_l ||v_l||_2^2
    v: [B, L, 4]
    returns: [B, 1]
    """
    return flatten(v).norm(dim=-1, keepdim=True).clamp_min(eps)

def geodesic_distance(
    x: torch.Tensor,  # [B, L, 4]
    y: torch.Tensor,  # [B, L, 4]
    eps: float = 1e-8,
) -> torch.Tensor:
    x = sphere_normalize(x, eps)
    y = sphere_normalize(y, eps)

    dot = (x * y).sum(dim=-1).clamp(-1.0 + 1e-7, 1.0 - 1e-7)  # [B, L]
    return torch.acos(dot)  # [B, L]


class DNADriftSphere(nn.Module):
    """
    DNA drifting on the product manifold (S^3_+)^L via the Fisher-Rao
    geometry on the simplex.

    Backbone contract:
        backbone(z, signal) -> logits [B, L, 4]

    Internal representation:
        X lives on (S^3_+)^L via X = sqrt(softmax(logits))

    Inference:
        Converts back via probs = X^2, then returns one-hot DNA sequences.
    """

    def __init__(
        self,
        backbone: nn.Module,
        seq_len: int,
        dim_noise: int,
        device: str | torch.device = "cpu",
        *,
        sigma: float = 0.35,
        max_step: float = 1.0,
        ignore_self_neg: bool = True,
        eps: float = 1e-8,
        eta: float = 1.0,
        kernel_type: str = "gaussian",   # "gaussian" | "laplace"
        use_grad_form: bool = False,
        loss_form: str = "clip",  # "clip" | "unit"
        kernel_norm: str = "ratio",  # "ratio" | "softmax"
        temperatures: Optional[Iterable[float]] = None,  # None -> [sigma]
        loss_reduction: str = "sum",  # "sum" -> sum-over-L then mean-over-B; "mean" -> mean-over-all
    ):
        super().__init__()
        self.net = backbone
        self.seq_len = seq_len
        self.dim_noise = dim_noise
        self.device = device
        self.sigma = float(sigma)
        self.max_step = float(max_step)
        self.ignore_self_neg = ignore_self_neg
        self.eps = float(eps)
        self.eta = float(eta)
        self.kernel_type = kernel_type
        self.use_grad_form = use_grad_form
        if loss_form not in {"clip", "unit"}:
            raise ValueError(f"Unknown loss_form: {loss_form}")
        self.loss_form = loss_form
        if kernel_norm not in {"ratio", "softmax"}:
            raise ValueError(f"Unknown kernel_norm: {kernel_norm}")
        self.kernel_norm = kernel_norm
        if temperatures is None:
            self.temperatures: Optional[List[float]] = None
        else:
            ts = [float(t) for t in temperatures]
            if len(ts) == 0:
                self.temperatures = None
            else:
                self.temperatures = ts
        if loss_reduction not in {"sum", "mean"}:
            raise ValueError(f"Unknown loss_reduction: {loss_reduction}")
        self.loss_reduction = loss_reduction

    def sample(self, signal: torch.Tensor, mode: str = "train") -> torch.Tensor:
        """
        signal: [B, L, Csig]

        returns:
            train     -> sphere points [B, L, 4] in (S^3_+)^L
            inference -> one-hot        [B, L, 4]
        """
        B, L, _ = signal.shape
        if L != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {L}")

        z = torch.randn(B, L, self.dim_noise, device=signal.device)
        logits = self.net(z, signal)              # [B, L, 4]
        probs = F.softmax(logits, dim=-1)         # simplex point per position
        X = probs_to_sphere(probs, self.eps)      # [B, L, 4] on (S^3_+)^L

        if mode == "train":
            return X
        elif mode == "inference":
            probs_out = sphere_to_probs(X, self.eps)
            idx = probs_out.argmax(dim=-1)
            return F.one_hot(idx, num_classes=ALPHABET_SIZE).float()
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _compute_V_at_temp(
        self,
        sigma: float,
        dist_pos: torch.Tensor,    # [B, B] normalized geodesic distances
        dist_neg: torch.Tensor,    # [B, B]
        log_pos: torch.Tensor,     # [B, B, L, 4] tangent log_x(y), possibly rescaled
        log_neg: torch.Tensor,     # [B, B, L, 4]
        eye: Optional[torch.Tensor],
        B: int,
        same_shape: bool,
        sqrt_L: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute V_pos, V_neg components at a single temperature `sigma`."""

        if self.kernel_type == "gaussian":
            log_k_pos = -0.5 * (dist_pos / sigma) ** 2
            log_k_neg = -0.5 * (dist_neg / sigma) ** 2
        elif self.kernel_type == "laplace":
            log_k_pos = -(dist_pos / sigma)
            log_k_neg = -(dist_neg / sigma)
        else:
            raise ValueError(f"Unknown kernel_type: {self.kernel_type}")

        if self.ignore_self_neg and same_shape:
            log_k_neg_for_norm = log_k_neg.masked_fill(eye, float("-inf"))
        else:
            log_k_neg_for_norm = log_k_neg

        mask_pos = torch.ones_like(log_k_pos, dtype=torch.bool)
        mask_neg = torch.ones_like(log_k_neg, dtype=torch.bool)
        if self.ignore_self_neg and same_shape:
            mask_neg = mask_neg & ~eye

        if self.kernel_norm == "softmax":
            W_pos = masked_row_softmax(log_k_pos, mask_pos, eps=self.eps)
            W_neg = masked_row_softmax(log_k_neg, mask_neg, eps=self.eps)
        else:  # "ratio"
            k_pos_masked = torch.exp(log_k_pos) * mask_pos.to(log_k_pos.dtype)
            k_neg_masked = torch.exp(log_k_neg) * mask_neg.to(log_k_neg.dtype)
            W_pos = k_pos_masked / k_pos_masked.sum(dim=1, keepdim=True).clamp_min(self.eps)
            W_neg = k_neg_masked / k_neg_masked.sum(dim=1, keepdim=True).clamp_min(self.eps)

        # Per-pair contribution: log tangent (vanilla) or kernel-gradient factor.
        if self.use_grad_form:
            if self.kernel_type == "gaussian":
                term_pos = log_pos / (sqrt_L * sigma ** 2)
                term_neg = log_neg / (sqrt_L * sigma ** 2)
            elif self.kernel_type == "laplace":
                min_laplace_dist = 0.01
                inv_dist_pos = 1.0 / dist_pos.clamp_min(min_laplace_dist)
                if same_shape and self.ignore_self_neg:
                    dist_neg_safe = dist_neg.masked_fill(eye, 1.0)
                else:
                    dist_neg_safe = dist_neg
                inv_dist_neg = 1.0 / dist_neg_safe.clamp_min(min_laplace_dist)
                term_pos = log_pos * inv_dist_pos.unsqueeze(-1).unsqueeze(-1) / (sqrt_L * sigma)
                term_neg = log_neg * inv_dist_neg.unsqueeze(-1).unsqueeze(-1) / (sqrt_L * sigma)
        else:
            term_pos = log_pos
            term_neg = log_neg

        V_pos = (W_pos.unsqueeze(-1).unsqueeze(-1) * term_pos).sum(dim=1)
        V_neg = (W_neg.unsqueeze(-1).unsqueeze(-1) * term_neg).sum(dim=1)

        # Diagnostics: raw kernel values (with self-mask applied for neg)
        k_pos = torch.exp(log_k_pos)
        k_neg = torch.exp(log_k_neg_for_norm)
        k_pos_sum = k_pos.sum(dim=1)
        k_neg_sum = k_neg.sum(dim=1)
        inter_stats = {
            "k_pos_mean": k_pos.mean(),
            "k_neg_mean": k_neg.mean(),
            "k_pos_sum_mean": k_pos_sum.mean(),
            "k_neg_sum_mean": k_neg_sum.mean(),
            "k_pos_sum_min": k_pos_sum.min(),
            "k_neg_sum_min": k_neg_sum.min(),
            "k_pos_sum_below_eps_frac": (k_pos_sum < self.eps).float().mean(),
            "k_neg_sum_below_eps_frac": (k_neg_sum < self.eps).float().mean(),
            "k_neg_over_k_pos_mean": (k_neg_sum / k_pos_sum.clamp_min(self.eps)).mean(),
        }
        return V_pos, V_neg, inter_stats

    def compute_V(
        self,
        X: torch.Tensor,      # [B, L, 4] on (S^3_+)^L
        X_pos: torch.Tensor,  # [B, L, 4] on (S^3_+)^L
        X_neg: torch.Tensor,  # [B, L, 4] on (S^3_+)^L
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Riemannian drift on the product manifold (S^3_+)^L. Geodesic distances
        are normalized by sqrt(L). When `temperatures` has >1 entries, per-τ V
        is RMS-normalized then summed (App. A.6).
        """
        L = X.shape[1]
        sqrt_L = L ** 0.5
        B = X.shape[0]
        same_shape = (X.shape[0] == X_neg.shape[0])

        dist_pos_raw, _ = pairwise_product_geodesic_distance(X, X_pos, self.eps)
        dist_neg_raw, _ = pairwise_product_geodesic_distance(X, X_neg, self.eps)
        dist_pos = dist_pos_raw / sqrt_L
        dist_neg = dist_neg_raw / sqrt_L

        log_pos = pairwise_sphere_log(X, X_pos, self.eps)  # [B, B, L, 4]
        log_neg = pairwise_sphere_log(X, X_neg, self.eps)  # [B, B, L, 4]

        eye = torch.eye(B, device=X.device, dtype=torch.bool) if same_shape else None

        temps = self.temperatures if self.temperatures else [self.sigma]
        normalize_per_temp = len(temps) > 1

        V_pos_total: Optional[torch.Tensor] = None
        V_neg_total: Optional[torch.Tensor] = None
        inter_stats_list: List[Dict[str, torch.Tensor]] = []
        lambda_per_temp: List[torch.Tensor] = []

        for sigma in temps:
            V_pos_t, V_neg_t, inter = self._compute_V_at_temp(
                sigma=float(sigma),
                dist_pos=dist_pos, dist_neg=dist_neg,
                log_pos=log_pos, log_neg=log_neg,
                eye=eye, B=B, same_shape=same_shape, sqrt_L=sqrt_L,
            )
            if normalize_per_temp:
                V_t = V_pos_t - V_neg_t
                lambda_t = V_t.pow(2).mean().sqrt().clamp_min(self.eps)
                V_pos_t = V_pos_t / lambda_t
                V_neg_t = V_neg_t / lambda_t
                lambda_per_temp.append(lambda_t.detach())
            V_pos_total = V_pos_t if V_pos_total is None else V_pos_total + V_pos_t
            V_neg_total = V_neg_t if V_neg_total is None else V_neg_total + V_neg_t
            inter_stats_list.append(inter)

        V = V_pos_total - V_neg_total
        V = sphere_project_tangent(X, V)

        Vp_f = flatten(V_pos_total)
        Vn_f = flatten(V_neg_total)
        stats: Dict[str, torch.Tensor] = {
            "dist_pos_mean": dist_pos.mean(),
            "dist_neg_mean": dist_neg.mean(),
            "V_pos_norm_mean": product_tangent_norm(V_pos_total, self.eps).mean(),
            "V_neg_norm_mean": product_tangent_norm(V_neg_total, self.eps).mean(),
            "V_norm_mean": product_tangent_norm(V, self.eps).mean(),
            "V_pos_neg_cos_mean": F.cosine_similarity(Vp_f, Vn_f, dim=-1).mean(),
        }
        for key in (
            "k_pos_mean", "k_neg_mean",
            "k_pos_sum_mean", "k_neg_sum_mean",
            "k_pos_sum_min", "k_neg_sum_min",
            "k_pos_sum_below_eps_frac", "k_neg_sum_below_eps_frac",
            "k_neg_over_k_pos_mean",
        ):
            stats[key] = torch.stack([s[key] for s in inter_stats_list]).mean()
        if normalize_per_temp and lambda_per_temp:
            lambdas = torch.stack(lambda_per_temp)
            stats["lambda_mean"] = lambdas.mean()
            stats["lambda_min"] = lambdas.min()
            stats["lambda_max"] = lambdas.max()

        return V, stats

    def get_loss(
        self,
        target_x: torch.Tensor,  # [B, L, 4] one-hot DNA target
        signal: torch.Tensor,    # [B, L, Csig]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Returns:
            loss, stats
        """
        X = self.sample(signal=signal, mode="train")  # [B, L, 4] on sphere product
        X_neg = X

        X_pos = target_x.float()  # [B, L, 4] one-hot -> on sphere product (corners)

        with torch.no_grad():
            V, stats = self.compute_V(X, X_pos, X_neg)
            V = self.eta * V

            V_norm_before = product_tangent_norm(V, self.eps)  # [B, 1]
            if self.loss_form == "clip":
                step_scale = self.max_step / V_norm_before.clamp_min(self.max_step)
            else:  # "unit"
                step_scale = self.max_step / V_norm_before.clamp_min(self.eps)
            V = V * step_scale.unsqueeze(-1)             # [B, 1, 1] -> [B, L, 4]

            X_tgt = sphere_exp(X, V, self.eps)

        stats["V_norm_before_mean"] = V_norm_before.mean()
        stats["V_norm_after_mean"] = product_tangent_norm(V, self.eps).mean()
        stats["X_norm_mean"] = flatten(X).norm(dim=-1).mean()
        stats["X_tgt_norm_mean"] = flatten(X_tgt).norm(dim=-1).mean()

        geo = geodesic_distance(X, X_tgt, self.eps)  # [B, L]
        sq = geo.pow(2)
        if self.loss_reduction == "sum":
            loss = sq.sum(dim=-1).mean()
        else:  # "mean"
            loss = sq.mean()
        return loss, stats
