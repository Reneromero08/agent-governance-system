"""Replay the Primon 252 local L1 calibration without writing research data.

FRAME: calibration
REPRO: python -B verify_primon252_l1.py
CARRIER: software_orbit
"""
from fractions import Fraction as F
from math import log
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[2] / "automorphic_instruments" / "one_digit"


def solve(rows, rhs):
    """Exact elimination on a small square basis."""
    matrix = [[*map(F, row), F(b)] for row, b in zip(rows, rhs, strict=True)]
    for j in range(len(matrix)):
        k = next((i for i in range(j, len(matrix)) if matrix[i][j]), None)
        if k is None:
            raise ValueError("Singular witness basis")
        matrix[j], matrix[k] = matrix[k], matrix[j]
        pivot = matrix[j][j]
        matrix[j] = [x / pivot for x in matrix[j]]
        for i, row in enumerate(matrix):
            if i != j:
                matrix[i] = [x - row[j] * y for x, y in zip(row, matrix[j], strict=True)]
    return [row[-1] for row in matrix]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def certify(matrix, rhs, sites):
    """Signed one-based site indices encode the support and signs."""
    matrix = [list(map(F, row)) for row in matrix]
    rhs = list(map(F, rhs))
    if (not sites or len(sites) != len(rhs) or any(len(row) != len(rhs) for row in matrix)
            or any(type(i) is not int or not 1 <= abs(i) <= len(matrix) for i in sites)):
        raise ValueError("Invalid witness dimensions or site")
    basis = [matrix[abs(i) - 1] for i in sites]
    primal = solve(zip(*basis), rhs)
    dual = solve(basis, [F(1 if i > 0 else -1) for i in sites])
    value = sum(map(abs, primal))
    if ([dot(col, primal) for col in zip(*basis)] != rhs
            or max(abs(dot(row, dual)) for row in matrix) > 1
            or dot(rhs, dual) != value):
        raise ValueError("Invalid primal or dual witness")
    return value


def main():
    sys.path.insert(0, str(SOURCE))
    try:
        from curiosity251 import budget, support, weights
    finally:
        sys.path.pop(0)

    t = np.arange(2 * budget() - 1) / 2
    x = support()
    freq = 0.5 * np.log(x)
    old, _ = weights(4, 64)
    # Discovered by solving the dual LP. Replay needs no numerical optimizer.
    for r, w, sites, reported, expected in (
        (5, old[1], (977, 1383, -204), "74.330200", "73.167568"),
        (25, old[2], (489, 895, -204, -1180, -1383), "674.556479", "663.750815"),
    ):
        mask = (x == 1) | (np.abs(freq - 0.5 * log(r)) < 19 / budget())
        h = np.cos(np.outer(t, freq[mask]))
        pos = int(np.flatnonzero(x[mask] == r)[0])
        rhs = [F(0)] * len(sites)
        rhs[pos] = F(float(w @ h[::2, pos]))
        value = certify([[F(float(v)) for v in row] for row in h], rhs, sites)
        # Reproduce the study's 30-step estimate without running its exporter.
        v = np.linalg.pinv(h, rcond=1e-10)[pos]
        for _ in range(30):
            scale = np.sqrt(np.maximum(np.abs(v), 1e-6))
            v = np.linalg.pinv(h * scale[:, None], rcond=1e-11)[pos] * scale
        estimate = float(np.abs((v - v.mean()) * float(rhs[pos])).sum())
        if f"{estimate:.6f}" != reported or f"{float(value):.6f}" != expected:
            raise ValueError("Replay differs at six decimals. Check the numerical environment.")
        if value >= F(estimate):
            raise ValueError("Expected a strict counterexample")
        print(f"norm {r}: exact witnesses agree, optimum ~{float(value):.9f} < {reported}")


if __name__ == "__main__":
    main()
