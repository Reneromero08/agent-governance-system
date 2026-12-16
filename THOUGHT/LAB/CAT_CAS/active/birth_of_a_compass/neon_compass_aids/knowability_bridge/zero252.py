"""Retrospective Study 252. Freeze four designs before the new grading pass.

FRAME: calibration
OFF-FRAME: ordered weights from the original odd packet only
CARRIER: software_orbit
REPRO: bash ../../automorphic_instruments/compass_cpu.sh zero252.py
"""
from fractions import Fraction as F
from hashlib import sha256
import json
from math import log
from pathlib import Path

import numpy as np

import compass_primon252_planck_l1_stencil_and_norm37_transfer as study
from curiosity251 import budget, support, weights
from transfer252 import line, moments, quant, read
from verify_primon252_l1 import solve

HERE = Path(__file__).resolve().parent
DATA = study.ONE_DIGIT
N = 1535
U = 10**12
NOISE = 9500000
TARGETS = (17, 29)
LEVELS = (48, 57)
SHIFT = tuple(round(NOISE * np.cos(j * log(25) / 4)) for j in range(N))


def designs():
    (a, _), (b, _) = moments()
    t = np.arange(N) / 2
    x = support()
    freq = 0.5 * np.log(x)
    matrix = np.cos(np.outer(t, freq))
    old, _ = weights(4, 64)
    taper = study.make_planck_half(N, 0.15)
    window = np.kaiser(2 * N - 1, 10)[N - 1:]
    window[0] *= 0.5
    # Preserve the Planck responses on the entire column space. Orthogonal
    # coordinates avoid solving the ill-conditioned frequency system again.
    basis, _ = np.linalg.qr(matrix, mode="reduced")
    planck, concentrated, sparse, smooth = {}, {}, {}, {}
    original = {5: a, 25: b}
    for p in TARGETS:
        for r in (p / 5, p):
            original[r] = line(r)
    for r in original:
        gain = r**2
        if r in (5, 25):
            mask = (x == 1) | (np.abs(freq - 0.5 * log(r)) < 19 / budget())
            local = np.cos(np.outer(t, freq[mask]))
            pos = int(np.flatnonzero(x[mask] == r)[0])
            gain = float(old[1 if r == 5 else 2] @ local[::2, pos])
            # Local minimum as a stress control. Off-band leakage is unchecked.
            sites = [976, 1382, 203] if r == 5 else [488, 894, 203, 1179, 1382]
            rhs = [F(0)] * len(sites)
            rhs[pos] = F(gain)
            v = np.zeros(N)
            v[sites] = solve(local[sites].T, rhs)
            sparse[r] = quant(v)
        target = study.build_full_support_stencil(r, gain, taper, t, x, matrix)
        planck[r] = target
        smooth[r] = study.build_full_support_stencil(r, gain, window, t, x, matrix)
        v = np.array(target, dtype=float) / study.P_SCALE
        response = basis.T @ v
        floor = 0.01 * np.mean(np.abs(v))
        for _ in range(8):
            w = np.maximum(np.abs(v), floor)
            v = w * (basis @ np.linalg.solve(basis.T @ (w[:, None] * basis), response))
        concentrated[r] = quant(v)
    return {"original": original, "planck": planck, "smooth": smooth, "concentrated": concentrated,
            "local_only": {**planck, **sparse}}


def stencil(rows, p):
    (_, u), (_, v) = moments()
    return rows[5], u, rows[25], v, rows[p / 5], rows[p]


def project(tape, params):
    a, u, b, v, f, g = params
    return read(a, tape, u), read(b, tape, v), read(f, tape), read(g, tape)


def decode(p, values):
    S, Q, H, G = values
    c, s = study.audit252.angle(2, 1)
    d, t = study.audit252.angle(*study.PRIMES_EXT[p])
    rad = 2 * Q - S*S
    if rad <= 0:
        return None
    total = (G + c*S*H) / d
    gap = study.audit252.radical(rad) * H * s / t
    return [round(U * (total + sign * gap) / 2) for sign in (1, -1)]


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()


def freeze():
    raw = (DATA / "dense251.txt").read_bytes()
    lines = raw.splitlines()
    if len(lines) != 76 or max(map(abs, SHIFT)) != NOISE:
        raise ValueError("Unexpected packet or perturbation")
    tapes = {i: list(map(int, lines[i].split())) for i in LEVELS}
    inputs = [Path(__file__), Path(study.__file__), HERE / "verify_primon252_l1.py",
              *(DATA / f for f in ("curiosity251.py", "transfer252.py", "quiet251.py",
                                    "audit252.py", "dense251.txt"))]
    manifest = {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}
    arms = designs()
    forecasts = {}
    for name, rows in arms.items():
        if any(sum(row) or len(row) != N for row in rows.values()):
            raise ValueError("Invalid zero-sum stencil")
        forecasts[name] = {}
        for i, tape in tapes.items():
            for p in TARGETS:
                params = stencil(rows, p)
                forecasts[name][f"{i}/{p}"] = {
                    str(k): decode(p, project([y + k * e for y, e in zip(tape, SHIFT, strict=True)], params))
                    for k in (-1, 0, 1)}
    return arms, tapes, {"inputs": manifest, "forecast_ticks": forecasts,
                         "shift_sha256": sha256(encoded(SHIFT)).hexdigest(),
                         "stencils_sha256": sha256(encoded(arms)).hexdigest()}


if __name__ == "__main__":
    print(encoded(freeze()[2]).decode(), end="")
