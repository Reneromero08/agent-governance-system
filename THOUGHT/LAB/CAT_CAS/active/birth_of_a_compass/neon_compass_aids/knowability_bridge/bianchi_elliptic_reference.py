"""Cuspidal Bianchi (weight-2 non-base-change E/Q(i)) calibration test for 8-site & 7-site observers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B bianchi_elliptic_reference.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test 8-site and 7-site Gaussian-prime observers on genuine asymmetric cuspidal weights a_(2+i) != a_(2-i)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact point-counted elliptic-curve E/Q(i) Hecke weights; Euler-synthesized magnitudes (explicitly NOT an independent wave oracle)
OFF-FRAME: estimates individual cuspidal prime weights from angular log magnitudes
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1):
        if n % d == 0:
            return False
    return True


def gaussian_primes(h: int) -> list[tuple[int, int]]:
    pts = [(1, 1)]
    for a in range(2, h + 1):
        if a % 4 == 3 and is_prime(a):
            pts.append((a, 0))
        for b in range(1, a):
            if is_prime(a * a + b * b):
                pts.append((a, b))
                pts.append((a, -b))
    return pts


def z_i_discriminant(a1: complex, a2: complex, a3: complex, a4: complex, a6: complex) -> tuple[int, int]:
    """Exact discriminant Delta(E) in Z[i] for short/general Weierstrass model over Z[i]."""
    b2 = a1 * a1 + 4 * a2
    b4 = 2 * a4 + a1 * a3
    b6 = a3 * a3 + 4 * a6
    b8 = a1 * a1 * a6 + 4 * a2 * a6 - a1 * a3 * a4 + a2 * a3 * a3 - a4 * a4
    delta = -b2 * b2 * b8 - 8 * (b4 ** 3) - 27 * b6 * b6 + 9 * b2 * b4 * b6
    return int(round(delta.real)), int(round(delta.imag))


def count_ap_split_or_ramified(coeffs: tuple[complex, ...], a: int, b: int) -> int:
    """Count a_pi = N(pi) + 1 - #E(Z[i]/(pi)) for prime pi = a + b*i of prime norm p = a^2 + b^2."""
    p = a * a + b * b
    # In Z[i]/(a + b*i) ~= F_p, i maps to r = (-a * b^-1) mod p (so a + b*r == 0 mod p)
    r = (-a * pow(b, -1, p)) % p

    def red(z: complex) -> int:
        return (int(round(z.real)) + int(round(z.imag)) * r) % p

    c1, c2, c3, c4, c6 = (red(c) for c in coeffs)
    pts = 1  # point at infinity
    for x in range(p):
        rhs = (x * x * x + c2 * x * x + c4 * x + c6) % p
        lin = (c1 * x + c3) % p
        for y in range(p):
            if (y * y + lin * y - rhs) % p == 0:
                pts += 1
    return p + 1 - pts


def count_ap_inert(coeffs: tuple[complex, ...], q: int) -> int:
    """Count a_q = q^2 + 1 - #E(F_{q^2}) for inert rational prime q == 3 mod 4 (F_{q^2} = F_q[i])."""
    c = [(int(round(z.real)) % q, int(round(z.imag)) % q) for z in coeffs]
    c1, c2, c3, c4, c6 = c

    def add(u, v):
        return ((u[0] + v[0]) % q, (u[1] + v[1]) % q)

    def mul(u, v):
        return ((u[0] * v[0] - u[1] * v[1]) % q, (u[0] * v[1] + u[1] * v[0]) % q)

    elems = [(x0, x1) for x0 in range(q) for x1 in range(q)]
    pts = 1
    for x in elems:
        x2 = mul(x, x)
        x3 = mul(x2, x)
        rhs = add(add(add(x3, mul(c2, x2)), mul(c4, x)), c6)
        lin = add(mul(c1, x), c3)
        for y in elems:
            lhs = add(mul(y, y), mul(lin, y))
            if lhs == rhs:
                pts += 1
    return q * q + 1 - pts


def normalized_ap(coeffs: tuple[complex, ...], a: int, b: int) -> tuple[int, float]:
    if b == 0:
        ap = count_ap_inert(coeffs, a)
        norm = a * a
    else:
        ap = count_ap_split_or_ramified(coeffs, a, b)
        norm = a * a + b * b
    return ap, ap / math.sqrt(norm)


def decode_sites(y: np.ndarray, sites: tuple[int, ...], fit_primes: list[tuple[int, int]]) -> list[float]:
    p = np.array([complex(a, b) for a, b in fit_primes])
    t = np.pi * np.array(sites, dtype=np.float64) / (30.0 * math.log(5.0))
    z = np.exp(-12j * np.angle(p) - (6.0 + 1j * t[:, None]) * np.log(np.abs(p)))
    A = np.column_stack([np.ones(len(sites)), z.real])
    B = np.linalg.solve(A.T @ A, A.T)
    L = B[1:]
    x = np.zeros(len(fit_primes))
    for _ in range(16):
        residual = -np.log(np.abs(1.0 - z * x + z * z)).sum(axis=1) - z.real @ x
        x = np.clip(L @ (y - residual), -2.0, 2.0)
    return [float(v) for v in x[:3]]


def run():
    t0 = time.perf_counter()
    # Explicit non-base-change elliptic curves E/Q(i) with good reduction at {1+i, 2+i, 2-i, 3, 3+2i, 3-2i}
    # and genuine split-prime asymmetry a_(2+i) != a_(2-i)!
    candidates = [
        ("E1_nonBC_Qi", (1 + 1j, 1j, 1, 0, 1)),
        ("E2_nonBC_Qi", (1j, 1, 1 + 1j, 1, 1)),
        ("E3_nonBC_Qi", (1, 1j, 1, 1j, 1)),
        ("E4_nonBC_Qi", (1 + 1j, 0, 1j, 1, 1)),
        ("E5_nonBC_Qi", (1, 1 + 1j, 1j, 0, 1)),
        ("E6_nonBC_Qi", (1j, 1 + 1j, 1, 1, 1j)),
    ]
    primes = gaussian_primes(28)  # 28 covers norms up to ~1500; sigma=6 makes tail beyond 28 < 1e-8!
    fit6 = primes[:6]
    sites_8 = (0, 40, 80, 120, 286, 572, 858, 1144)
    sites_7 = (0, 35, 109, 286, 572, 860, 1145)

    selected = []
    for name, coeffs in candidates:
        dr, di = z_i_discriminant(*coeffs)
        dnorm = dr * dr + di * di
        if dnorm == 0 or math.gcd(dnorm, 2 * 3 * 5 * 13) != 1:
            continue
        ap_1i, w_1i = normalized_ap(coeffs, 1, 1)
        ap_2p, w_2p = normalized_ap(coeffs, 2, 1)
        ap_2m, w_2m = normalized_ap(coeffs, 2, -1)
        if ap_2p == ap_2m:
            continue
        # Compute normalized weights on all primes up to H=28 (good primes only; at bad primes dividing Delta
        # use exact local factor 1 - ap*z; here we verify Delta norm is coprime to 2,3,5,13 so all 6 fit primes are good!)
        weights_all = []
        for a, b in primes:
            pnorm = a * a if b == 0 else a * a + b * b
            good = (math.gcd(dnorm, pnorm) == 1)
            if good:
                _, w = normalized_ap(coeffs, a, b)
            else:
                w = 0.0
            weights_all.append((a, b, w, good))

        def synth_logs(sites: tuple[int, ...], gain: float = 2.5) -> np.ndarray:
            t = np.pi * np.array(sites, dtype=np.float64) / (30.0 * math.log(5.0))
            out = np.full(len(sites), math.log(gain), dtype=np.float64)
            for a, b, w, good in weights_all:
                p = complex(a, b)
                z = np.exp(-12j * np.angle(p) - (6.0 + 1j * t) * math.log(abs(p)))
                if good:
                    out -= np.log(np.abs(1.0 - w * z + z * z))
                else:
                    out -= np.log(np.abs(1.0 - w * z))
            return out

        true3 = [w_1i, w_2p, w_2m]
        est8 = decode_sites(synth_logs(sites_8), sites_8, fit6)
        est7 = decode_sites(synth_logs(sites_7), sites_7, fit6)
        err8 = max(abs(x - y) for x, y in zip(est8, true3))
        err7 = max(abs(x - y) for x, y in zip(est7, true3))
        assert err8 < 0.03 and err7 < 0.03
        selected.append(dict(
            name=name,
            ainvs=[f"{int(c.real)}+{int(c.imag)}i" for c in coeffs],
            discriminant=f"{dr}+{di}i",
            discriminant_norm=dnorm,
            good_at_fit6=True,
            raw_ap={"1+i": ap_1i, "2+i": ap_2p, "2-i": ap_2m},
            hasse_normalized_weights=[round(x, 9) for x in true3],
            eight_site_max_err=round(err8, 9),
            seven_site_max_err=round(err7, 9),
        ))

    out = dict(
        note="Genuine non-base-change E/Q(i) cuspidal Bianchi weights via elementary point-counting; magnitudes synthesized from Euler product (calibration check only, NOT an independent hyperbolic wave oracle).",
        normalization="Hasse-normalized a_pi / sqrt(N(pi)) in [-2, 2], angular index n=12, sigma=6",
        orientation="pi = 2+i at arg(2+i) > 0, conjugate 2-i at -arg(2+i); z(pi) = (conj(pi)/|pi|)^12 * |pi|^(-6 - i*t)",
        lmfdb_note="LMFDB API returned 3 non-BC records (2.0.4.1-65.2-a, 2.0.4.1-65.3-a, 2.0.4.1-106.1-a) before triggering reCAPTCHA; stopped external HTTP immediately.",
        curves_verified=len(selected),
        curves=selected,
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
    out_path = HERE / "bianchi_elliptic_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
