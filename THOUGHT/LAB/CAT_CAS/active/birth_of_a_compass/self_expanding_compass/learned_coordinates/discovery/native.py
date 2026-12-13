"""Learn a cyclic binary intervention with NativeEigenCore and signed slot codes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from common import check
from views import SLOTS

import numpy as np
import torch
from torch import nn
from EIGEN_HOLO.eigen_buddy.core.engine import NativeEigenCore
from EIGEN_HOLO.eigen_buddy.core.phase import unit_phasors

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


class Aperture(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = NativeEigenCore(d=16, heads=4, layers=1)
        self.head = nn.Linear(32, 1, bias=False)
        self.double()

    def forward(self, erase=False):
        # The same two tokens at each slot, except for an orthogonal phase code.
        # Every slot has identical amplitudes and the same readout parameters.
        z = torch.ones((SLOTS, 2, 16), dtype=torch.complex128)
        z[:, 0] *= 1j
        for k in range(SLOTS):
            for j in range(16):
                if (j & k).bit_count() % 2:
                    z[k, 0, j] *= -1
        if erase:
            z = z.abs().to(z.dtype)
        out, _ = self.core(unit_phasors(z))
        return self.head(torch.view_as_real(out[:, -1]).reshape(SLOTS, 32)).flatten()

    @torch.no_grad()
    def emit(self, erase=False):
        logits = self(erase)
        check(torch.isfinite(logits).all(), "Invalid native score")
        return sum((int(x > 0) << j) for j, x in enumerate(logits.tolist()))

    def export(self):
        return {k: v.detach().numpy().astype("<f8").tobytes().hex()
                for k, v in self.state_dict().items()}

    @classmethod
    def reopen(cls, weights):
        obj = cls().eval()
        tensors = obj.state_dict()
        check(set(weights) == set(tensors), "Missing or surplus tensors")
        for k, v in tensors.items():
            w = torch.from_numpy(np.frombuffer(bytes.fromhex(weights[k]), dtype="<f8").copy())
            check(w.numel() == v.numel() and torch.isfinite(w).all(), "Damaged native tensor")
            v.copy_(w.view(v.shape))
        check(weights == obj.export(), "Noncanonical weights")
        return obj
