import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDilatedBlock(nn.Module):
    def __init__(self, hidden_dim: int, dilation: int):
        super().__init__()
        padding = dilation * (9 - 1) // 2  # same-length output for kernel_size=9

        self.norm = nn.GroupNorm(num_groups=1, num_channels=hidden_dim, eps=1e-5)
        self.conv = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=9,
            padding=padding,
            dilation=dilation,
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, L]
        """
        h = self.norm(x)
        h = self.conv(h)
        h = self.act(h)
        return x + h


class PromoterModel(nn.Module):
    """
    Promoter model using the RMF promoter CNN backbone with all time-dependent parts removed.

    Public API:
        z:      [B, L, dim_noise]
        signal: [B, L, dim_signal]
        logits: [B, L, 4]
    """

    def __init__(
        self,
        dim_noise: int,
        dim_signal: int = 1,
        hidden_dim: int = 256,
        alphabet_size: int = 4,
    ):
        super().__init__()

        self.dim_noise = dim_noise
        self.dim_signal = dim_signal
        self.hidden_dim = hidden_dim
        self.alphabet_size = alphabet_size

        inp_dim = dim_noise + dim_signal

        self.input_conv = nn.Conv1d(
            in_channels=inp_dim,
            out_channels=hidden_dim,
            kernel_size=9,
            padding=4,
            dilation=1,
        )
        self.input_act = nn.SiLU()

        # 20 residual blocks with the RMF dilation schedule.
        dilations = [1, 1, 4, 16, 64] * 4
        self.blocks = nn.ModuleList(
            [ResidualDilatedBlock(hidden_dim, d) for d in dilations]
        )

        self.final_conv1 = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=1,
        )
        self.final_conv2 = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=alphabet_size,
            kernel_size=1,
        )

    def forward(self, z: torch.Tensor, signal: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z:      [B, L, dim_noise]
            signal: [B, L, dim_signal]

        Returns:
            logits: [B, L, 4]
        """
        if z.ndim != 3:
            raise ValueError(
                f"z must have shape [B, L, dim_noise], got {tuple(z.shape)}"
            )
        if signal.ndim != 3:
            raise ValueError(
                f"signal must have shape [B, L, dim_signal], got {tuple(signal.shape)}"
            )
        if z.shape[:2] != signal.shape[:2]:
            raise ValueError(
                f"z and signal must match in batch/length dims, got {tuple(z.shape)} vs {tuple(signal.shape)}"
            )

        x = torch.cat([z, signal], dim=-1).transpose(1, 2)  # [B, C, L]

        x = self.input_act(self.input_conv(x))
        for block in self.blocks:
            x = block(x)
        x = self.final_conv1(x)
        x = F.gelu(x)
        x = self.final_conv2(x)

        return x.transpose(1, 2)
