"""Shared complex attention, position encoding and two-equation training data."""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexPositionEncoding(nn.Module):
    """Keep the original buffer name so each curriculum can reload its checkpoints."""
    buffer_name = "phase"

    def __init__(self, d, max_seq=512):
        super().__init__()
        pos = torch.arange(max_seq).unsqueeze(1).float()
        dim = torch.arange(d).float()
        self.register_buffer(self.buffer_name, pos / (10000.0 ** (2.0 * dim / d)))

    def forward(self, z):
        theta = getattr(self, self.buffer_name)[:z.shape[1]]
        c, s = theta.cos().unsqueeze(0), theta.sin().unsqueeze(0)
        return torch.complex(z.real * c - z.imag * s, z.real * s + z.imag * c)


class CPE(ComplexPositionEncoding):
    buffer_name = "ph"

    def __init__(self, d, ms=512):
        super().__init__(d, ms)


class BA(nn.Module):
    """Bidirectional attention using the real part of the Hermitian product."""

    def __init__(self, d=32, H=4):
        super().__init__()
        self.H = H
        self.dh = d // H
        self.sc = 1.0 / math.sqrt(self.dh)
        # The names and initialization order are part of the existing checkpoints.
        for name in ("qr", "qi", "kr", "ki", "vr", "vi", "or_", "oi"):
            setattr(self, name, nn.Linear(d, d, bias=False))
        for layer in self.children():
            nn.init.normal_(layer.weight, std=0.02)

    def forward(self, x):
        batch, length, _ = x.shape

        def project(real, imag):
            a = real(x.real) - imag(x.imag)
            b = real(x.imag) + imag(x.real)
            return (a.view(batch, length, self.H, self.dh).transpose(1, 2),
                    b.view(batch, length, self.H, self.dh).transpose(1, 2))

        qr, qi = project(self.qr, self.qi)
        kr, ki = project(self.kr, self.ki)
        vr, vi = project(self.vr, self.vi)
        scores = (qr @ kr.transpose(-2, -1) + qi @ ki.transpose(-2, -1)) * self.sc
        attention = F.softmax(scores, dim=-1)
        real = (attention @ vr).transpose(1, 2).contiguous().view(batch, length, -1)
        imag = (attention @ vi).transpose(1, 2).contiguous().view(batch, length, -1)
        return torch.complex(self.or_(real) - self.oi(imag), self.or_(imag) + self.oi(real))


class BidiAttn(BA):
    """Keep the constructor spelling used by sections 1 and 2."""

    def __init__(self, d=32, heads=4):
        super().__init__(d, heads)


def gen_sys(n, mv=6):
    """Sample n systems, skipping singular ones as in the original experiments."""
    data = []
    for _ in range(n):
        x, y = random.randint(0, mv), random.randint(0, mv)
        a1, b1 = random.randint(1, mv), random.randint(0, mv)
        a2, b2 = random.randint(0, mv), random.randint(1, mv)
        if a1 * b2 != a2 * b1:
            data.append(([a1, b1, a1*x + b1*y, a2, b2, a2*x + b2*y], [x, y]))
    return data
