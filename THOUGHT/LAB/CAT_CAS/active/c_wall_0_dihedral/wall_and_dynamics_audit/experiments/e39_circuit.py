"""e39_circuit.py - the phase-estimation circuit, built from public data only.

FRAME: bridge

CONSTRUCTION INPUTS: n_mod, a, t, w. No order, no factor, no answer.

VERIFICATION INPUTS: none. The circuit returns a probability distribution and knows
nothing about the order. Verification lives in E39_qpe.py.

The unitary is U|y> = |a y mod n_mod>, a permutation, hence unitary. The controlled
powers are permutations too. The inverse QFT is a fixed matrix on the control register.
"""
from __future__ import annotations

import numpy as np


def _hadamard_all(t: int) -> np.ndarray:
    base = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    out = np.array([[1.0]])
    for _ in range(t):
        out = np.kron(out, base)
    return out


def qpe_distribution(n_mod: int, a: int, t: int, w: int) -> np.ndarray:
    """Probability of each t-bit control outcome, from (n_mod, a, t, w) alone."""
    dim_c = 1 << t
    dim_w = 1 << w
    state = np.zeros((dim_c, dim_w), dtype=complex)
    state[0, 1 % dim_w] = 1.0

    state = _hadamard_all(t) @ state

    for j in range(t):
        power = pow(a, 1 << j, n_mod)
        perm = np.array([(power * y) % n_mod if y < n_mod else y
                         for y in range(dim_w)], dtype=np.int64)
        for x in range(dim_c):
            if (x >> j) & 1:
                old = state[x].copy()
                state[x, perm] = old

    grid = np.arange(dim_c)
    qft = np.exp(2j * np.pi * np.outer(grid, grid) / dim_c) / np.sqrt(dim_c)
    state = qft.conj().T @ state

    prob = (np.abs(state) ** 2).sum(axis=1)
    return prob / prob.sum()


def recover_order(n_mod: int, a: int, x: int, t: int):
    """First convergent denominator q of x / 2^t with a^q = 1 mod n_mod."""
    num, den = int(x), 1 << t
    p_prev, q_prev = 0, 1
    p_cur, q_cur = 1, 0
    while den:
        quot = num // den
        p_prev, p_cur = p_cur, quot * p_cur + p_prev
        q_prev, q_cur = q_cur, quot * q_cur + q_prev
        num, den = den, num - quot * den
        cand = q_cur
        if cand > 0:
            # the convergent denominator is order / gcd(k, order); try multiples
            for mult in range(1, n_mod // cand + 1):
                trial = cand * mult
                if pow(a, trial, n_mod) == 1:
                    return trial
    return None
