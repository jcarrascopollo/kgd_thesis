from __future__ import annotations

from typing import Dict, Tuple, Iterable, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


ALPHABET_SIZE = 4  # A, C, G, T


def flatten_seq(x: torch.Tensor) -> torch.Tensor:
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
    Per-row softmax restricted to kept entries.
    Mathematically equal to (exp(log_w) * mask) / (exp(log_w) * mask).sum(dim=1, keepdim=True),
    but computed via softmax with internal max-subtraction so it does not underflow
    when all log_w in a row are very negative.

    Rows with no kept entries return all-zero weights.
    """
    has_any = mask.any(dim=1, keepdim=True)
    masked = log_w.masked_fill(~mask, float("-inf"))
    safe = torch.where(has_any, masked, torch.zeros_like(masked))
    w = torch.softmax(safe, dim=1) * mask.to(log_w.dtype)
    return w / w.sum(dim=1, keepdim=True).clamp_min(eps)


class DNADrift(nn.Module):
    """
    Euclidean DNA drifting model.

    Backbone contract:
        backbone(z, signal) -> logits [B, L, 4]

    Training representation:
        X lives in Euclidean space as probabilities in [0,1], summing to 1 per position.

    Inference:
        Returns one-hot DNA sequences.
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
        eps: float = 1e-6,
        eta: float = 1.0,
        kernel_type: str = "gaussian", # gaussian | laplace
        use_grad_form: bool = False,
        loss_form: str = "clip",  # "clip" | "unit"
        kernel_norm: str = "ratio",  # "ratio" | "softmax"
        temperatures: Optional[Iterable[float]] = None,  # None -> [sigma]
        loss_reduction: str = "sum",  # "sum" -> sum-over-(L,4) then mean-over-B; "mean" -> mean-over-all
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
            train     -> probabilities [B, L, 4]
            inference -> one-hot       [B, L, 4]
        """
        B, L, _ = signal.shape
        if L != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {L}")

        z = torch.randn(B, L, self.dim_noise, device=signal.device)
        logits = self.net(z, signal)  # [B, L, 4]
        probs = F.softmax(logits, dim=-1)

        if mode == "train":
            return probs
        elif mode == "inference":
            idx = probs.argmax(dim=-1)
            return F.one_hot(idx, num_classes=ALPHABET_SIZE).float()
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _compute_V_at_temp(
        self,
        sigma: float,
        dist_pos: torch.Tensor,    # [B, B] normalized distances
        dist_neg: torch.Tensor,    # [B, B]
        diff_pos: torch.Tensor,    # [B, B, L, 4]
        diff_neg: torch.Tensor,    # [B, B, L, 4]
        eye: Optional[torch.Tensor],
        B: int,
        same_shape: bool,
        sqrt_dim: float,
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
            W_pos = k_pos_masked / k_pos_masked.sum(dim=1, keepdim=True)
            W_neg = k_neg_masked / k_neg_masked.sum(dim=1, keepdim=True)

        # Per-pair contribution: diff (vanilla) or kernel-gradient factor (grad form).
        if self.use_grad_form:
            if self.kernel_type == "gaussian":
                term_pos = diff_pos / (sqrt_dim * sigma ** 2)
                term_neg = diff_neg / (sqrt_dim * sigma ** 2)
            elif self.kernel_type == "laplace":
                min_laplace_dist = 0.01
                inv_dist_pos = 1.0 / dist_pos.clamp_min(min_laplace_dist)
                if same_shape and self.ignore_self_neg:
                    dist_neg_safe = dist_neg.masked_fill(eye, 1.0)
                else:
                    dist_neg_safe = dist_neg
                inv_dist_neg = 1.0 / dist_neg_safe.clamp_min(min_laplace_dist)
                term_pos = diff_pos * inv_dist_pos.unsqueeze(-1).unsqueeze(-1) / (sqrt_dim * sigma)
                term_neg = diff_neg * inv_dist_neg.unsqueeze(-1).unsqueeze(-1) / (sqrt_dim * sigma)
        else:
            term_pos = diff_pos
            term_neg = diff_neg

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
        X: torch.Tensor,  # [B, L, 4]
        X_pos: torch.Tensor,  # [B, L, 4]
        X_neg: torch.Tensor,  # [B, L, 4]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Euclidean drift. Pairwise distances on flattened sequences are
        normalized by sqrt(D). When `temperatures` is set, computes V_τ at each
        temperature and aggregates V = sum_τ V_τ (multi-temp drifting, App. A.6).
        """
        Xf = flatten_seq(X)
        Xpf = flatten_seq(X_pos)
        Xnf = flatten_seq(X_neg)
        dim_x = Xf.shape[-1]
        sqrt_dim = dim_x ** 0.5
        B = X.shape[0]
        same_shape = (X.shape[0] == X_neg.shape[0])

        dist_pos = torch.cdist(Xf, Xpf) / sqrt_dim
        dist_neg = torch.cdist(Xf, Xnf) / sqrt_dim

        diff_pos = X_pos.unsqueeze(0) - X.unsqueeze(1)
        diff_neg = X_neg.unsqueeze(0) - X.unsqueeze(1)

        eye = torch.eye(B, device=X.device, dtype=torch.bool) if same_shape else None

        temps = self.temperatures if self.temperatures else [self.sigma]
        # Drift normalization (App. A.6) is only applied when aggregating across
        # multiple temperatures: each per-τ drift V_τ is divided by its RMS scale
        # λ_τ = sqrt(E[(1/D)·||V_τ||²]) before summing.
        normalize_per_temp = len(temps) > 1

        V_pos_total: Optional[torch.Tensor] = None
        V_neg_total: Optional[torch.Tensor] = None
        inter_stats_list: List[Dict[str, torch.Tensor]] = []
        lambda_per_temp: List[torch.Tensor] = []

        for sigma in temps:
            V_pos_t, V_neg_t, inter = self._compute_V_at_temp(
                sigma=float(sigma),
                dist_pos=dist_pos, dist_neg=dist_neg,
                diff_pos=diff_pos, diff_neg=diff_neg,
                eye=eye, B=B, same_shape=same_shape, sqrt_dim=sqrt_dim,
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

        Vp_f = flatten_seq(V_pos_total)
        Vn_f = flatten_seq(V_neg_total)
        Vf = flatten_seq(V)
        stats: Dict[str, torch.Tensor] = {
            "dist_pos_mean": dist_pos.mean(),
            "dist_neg_mean": dist_neg.mean(),
            "V_pos_norm_mean": Vp_f.norm(dim=-1).mean(),
            "V_neg_norm_mean": Vn_f.norm(dim=-1).mean(),
            "V_norm_mean": Vf.norm(dim=-1).mean(),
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
        signal: torch.Tensor,  # [B, L, Csig]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        X = self.sample(signal=signal, mode="train")  # [B, L, 4]
        X_neg = X
        X_pos = target_x.float()

        with torch.no_grad():
            V, stats = self.compute_V(X, X_pos, X_neg)
            V = self.eta * V

            V_norm_before = flatten_seq(V).norm(dim=-1, keepdim=True)  # [B, 1]
            if self.loss_form == "clip":
                # cap V_norm at max_step (loss = ||V||^2 if V_norm < max_step)
                scale = self.max_step / V_norm_before.clamp_min(self.max_step)
            else:  # "unit"
                # always rescale ||V|| to max_step; loss depends on V's direction only
                scale = self.max_step / V_norm_before.clamp_min(self.eps)
            V = V * scale.unsqueeze(-1)  # [B, 1, 1] -> broadcasts to [B, L, 4]

            X_tgt = X + V

        stats["V_norm_before_mean"] = V_norm_before.mean()
        stats["V_norm_after_mean"] = flatten_seq(V).norm(dim=-1).mean()
        stats["X_norm_mean"] = flatten_seq(X).norm(dim=-1).mean()
        stats["X_tgt_norm_mean"] = flatten_seq(X_tgt).norm(dim=-1).mean()

        residual = X - X_tgt
        if self.loss_reduction == "sum":
            loss = residual.pow(2).sum(dim=(-1, -2)).mean()
        else:  # "mean"
            loss = residual.pow(2).mean()
        return loss, stats
