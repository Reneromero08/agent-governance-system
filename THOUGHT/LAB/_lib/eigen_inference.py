"""Eigen Buddy Wall 1 inference for unrestricted Lab callers.

The sealed harness requires standalone candidates. Their own walk policy stays
explicit because the Gen 5, Gen 6 and adaptive horizons have different bodies.
See python -B -m _tools.lab run eigen-inference for byte-pinned parity checks.
"""
import math
from typing import Sequence, Tuple

_MASK32 = 0xFFFFFFFF
_LCG_A = 1664525
_LCG_C = 1013904223
_LCG_INV_A = 4276115653
_LCG_INV_C = 634785765

# Exact distilled 14 -> 12 -> 1 weights from eigen_buddy_wall1_gen3_expander_hop.py
_W1: Tuple[Tuple[float, ...], ...] = (
    (-1.4674, 1.0863, -11.6854, -3.8992, 1.9332, 1.7914, -4.8452, 5.2236, -4.6713, -0.6984, -1.0343, -2.2671, -0.6613, -2.0765),
    (-7.3953, -7.4921, -1.8423, 1.4439, -0.0747, -5.8993, 1.4129, 5.0963, -8.8442, -2.9819, 2.7721, 3.6617, 0.7232, 6.6894),
    (4.7826, 4.5296, 0.8718, 6.2732, -2.7932, -3.1409, 3.5608, -10.8205, 2.7955, -2.0054, 0.5047, -2.396, -1.9076, 0.7273),
    (-1.1208, -0.781, 0.3033, -1.3321, -11.1714, 2.7242, -0.4286, 9.1124, -9.6433, -0.2835, -0.2687, 2.838, -2.229, -0.4042),
    (-0.5589, -0.2276, 0.0275, 11.3473, -1.685, -1.4036, 6.1496, -5.8556, 6.0089, 1.1426, -0.213, 2.284, -0.1639, 4.1326),
    (4.7338, 6.1744, -2.9584, -2.4626, 2.9732, -0.9939, 0.6458, -8.0786, 8.5351, 4.2171, -0.8868, -0.7651, 0.9513, -1.4529),
    (2.0908, 1.4426, 3.0628, 8.3649, -4.1097, -1.4982, 6.5659, -5.4571, 5.1739, 3.4714, 1.0263, -0.1953, 0.5586, 2.851),
    (-0.9138, -0.4802, -1.8618, 0.5954, 1.543, -3.5498, 4.8935, 1.9273, -2.225, -0.2509, -4.2741, 1.6593, -5.931, 5.7146),
    (-0.6989, -1.2292, 3.8068, -3.2499, -0.6582, 5.0629, -4.0079, 7.3631, -6.7292, -1.0347, 1.5468, -1.4181, 4.7509, -0.9893),
    (-3.8507, -4.1375, 0.5131, -3.9613, 3.856, 2.8835, -3.3246, 8.5684, -3.4595, -1.0557, -0.4403, 0.2526, 4.843, -0.8015),
    (3.4787, 2.9527, 3.0667, 3.3411, -0.2, -0.7495, 3.5725, 4.0412, -1.1566, 1.3522, -6.3467, -1.5367, -9.6059, -1.2723),
    (4.6812, 3.9561, 4.3999, 4.3299, 0.2078, -0.8734, 3.0723, 3.563, -0.3483, 1.0272, -5.8485, -0.2513, -8.3836, 1.3593),
)
_B1: Tuple[float, ...] = (
    7.2481, 4.3115, 3.084, 3.0959, -8.7164, -3.1048,
    -8.6311, -1.5709, -3.1134, -2.7327, -2.4576, -4.3858,
)
_W2: Tuple[float, ...] = (
    7.7859, 6.7158, -6.4334, 5.9989, -7.9575, -5.4736,
    -8.1248, 3.9032, 6.3858, 6.4503, 4.9937, 5.4548,
)
_B2: float = -1.2127


class CatalyticLCG:
    """Reversible 32-bit walk register shared by the four later C-Wall candidates."""

    __slots__ = ("tape", "word", "total_draws", "total_reversals")

    def __init__(self, tape: bytearray) -> None:
        self.tape = tape
        self.word = int.from_bytes(tape, "little")
        self.total_draws = 0
        self.total_reversals = 0

    def begin(self, salt: int) -> int:
        s32 = salt & _MASK32
        self.word = (self.word + s32) & _MASK32
        return s32

    def draw(self) -> int:
        self.word = (self.word * _LCG_A + _LCG_C) & _MASK32
        self.total_draws += 1
        return self.word

    def end(self, salt32: int, draws: int) -> None:
        x = self.word
        for _ in range(draws):
            x = (x * _LCG_INV_A + _LCG_INV_C) & _MASK32
        self.total_reversals += draws
        self.word = (x - salt32) & _MASK32

    def flush_to_tape(self) -> None:
        self.tape[:] = self.word.to_bytes(4, "little")


def distilled_score_v3(feat: Sequence[float]) -> float:
    """Preserve scalar accumulation order and the original tanh implementation."""
    if len(feat) != 14:
        raise ValueError("Expected exactly 14 features")
    acc = _B2
    for j in range(12):
        z = _B1[j]
        wj = _W1[j]
        for i in range(14):
            z += wj[i] * feat[i]
        acc += _W2[j] * math.tanh(z)
    return acc


def local_features_v3(g, u, cat_rng, *, flux, n_walks=1):
    """Use the caller's graph, forward and backward flux policy, and walk register."""
    od, idg = g.out_degree(u), g.in_degree(u)
    oo = io = oi = ii = 0
    min_oo = min_io = 999999 if od else 0
    min_oi = 999999 if idg else 0
    for i in range(od):
        v = g.out_neighbor(u, i)
        ov, iv = g.out_degree(v), g.in_degree(v)
        oo += ov
        io += iv
        min_oo = min(min_oo, ov)
        min_io = min(min_io, iv)
    for i in range(idg):
        v = g.in_neighbor(u, i)
        ov, iv = g.out_degree(v), g.in_degree(v)
        oi += ov
        ii += iv
        min_oi = min(min_oi, ov)
    f6, f12 = flux(g, u, True, cat_rng, n_walks=n_walks)
    b6, b12 = flux(g, u, False, cat_rng, n_walks=n_walks)
    return [
        od / 8.0, idg / 8.0, (od - idg) / 8.0,
        (oo / od if od else 0.0) / 8.0, min_oo / 8.0,
        (io / od if od else 0.0) / 8.0, min_io / 8.0,
        (oi / idg if idg else 0.0) / 8.0, min_oi / 8.0,
        (ii / idg if idg else 0.0) / 8.0, f6, b6, f12, b12,
    ]
