"""Unit phase, circular order and the learned per-channel phase shift."""
import torch
import torch.nn as nn


def unit_phasors(z):
    """Normalize complex directions, leaving silent channels at zero."""
    amplitude = z.abs()
    return z / amplitude.masked_fill(amplitude == 0, 1)


def circular_order(z, dim=-1):
    """Mean resultant length over active directions. All silent gives zero."""
    directions = unit_phasors(z)
    count = (z != 0).sum(dim=dim)
    return (directions.sum(dim=dim).abs() / count.clamp_min(1)).clamp_max(1)


class PhaseAccumulator(nn.Module):
    """Layer-wise learned phase shift. Init 0.1 avoids dead gradient."""
    def __init__(self, d):
        super().__init__()
        self.ang = nn.Parameter(torch.ones(d) * 0.1)

    def forward(self, z):
        c, s = torch.cos(self.ang), torch.sin(self.ang)
        return torch.complex(z.real * c - z.imag * s,
                            z.real * s + z.imag * c)
