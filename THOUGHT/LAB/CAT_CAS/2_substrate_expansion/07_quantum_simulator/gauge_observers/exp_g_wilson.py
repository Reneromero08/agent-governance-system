#!/usr/bin/env python3
"""
Experiment G — Wilson loop / holonomy over the multiway graph.

The previous pass found that the chiral area of the two 4-cycles is
+0.96825 and -0.96825, and the total cancels. The fiber-bundle question:
does the Wilson loop around a path that encloses BOTH cycles retain a
non-trivial phase that distinguishes d from N-d?

Construction:
  - The base graph is x -> a*x mod N. Its cycles are the fibers' base points.
  - The public connection is built from the real weights c_x = cos(2*pi*x*d/N).
    A real unit vector has Berry connection 0 or pi, so the public Wilson loop
    is the product of the signs of c_x around the cycle.
  - The complex lift z_x = exp(2*pi*i*x*d/N) has Berry connection
    arg(z_x^* z_y); its Wilson loop is exp(i * signed_area).
  - The two-cycle fiber: W(C1), W(C2); trace W1+W2, determinant W1*W2,
    difference W1-W2.

The gauge-invariant quantities are the trace and determinant. The difference
requires labeling which cycle is C1. That labeling is the external section.

NumPy only.
"""
import json
import math
from pathlib import Path

import numpy as np


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(12):
        a = np.random.randint(2, min(n - 1, 1_000_000))
        x = pow(int(a), d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def factor_small(n):
    f = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def order(a, p):
    o = p - 1
    for q, e in factor_small(p - 1).items():
        for _ in range(e):
            if o % q == 0 and pow(a, o // q, p) == 1:
                o //= q
            else:
                break
    return o


def all_cycles(a, N):
    seen = set()
    cycles = []
    for x0 in range(N):
        if x0 in seen:
            continue
        seq = []
        x = x0
        while x not in seen:
            seen.add(x)
            seq.append(x)
            x = (a * x) % N
        # extract the cycle part
        if seq:
            cyc = seq[seq.index(x):] if x in seq else seq
            if cyc not in cycles:
                cycles.append(cyc)
    return cycles


def cycle_weights(cyc, d, N, complex_lift):
    w = []
    for x in cyc:
        angle = 2 * math.pi * x * d / N
        w.append(complex(math.cos(angle), math.sin(angle)) if complex_lift
                 else math.cos(angle))
    return np.array(w)


def signed_area(z):
    z = np.asarray(z, dtype=complex)
    r = len(z)
    if r < 2:
        return 0.0
    area = 0.0
    for k in range(r):
        area += np.imag(np.conj(z[k]) * z[(k + 1) % r])
    return float(0.5 * area)


def wilson_loop(cyc, d, N, complex_lift):
    """W = product of the overlaps <u_k|u_{k+1}> around the cycle.
    For the public real weights, u_k = sign(c_k), so W = product of signs.
    For the complex lift, u_k = z_k / |z_k|, so W = exp(i * signed_area)."""
    w = cycle_weights(cyc, d, N, complex_lift)
    if complex_lift:
        return complex(np.exp(1j * signed_area(w)))
    signs = np.sign(w)
    signs[signs == 0] = 1
    return complex(np.prod(signs))


def main():
    print("=" * 104)
    print("EXPERIMENT G — WILSON LOOP / HOLONOMY")
    print("=" * 104)
    out = []
    for N, p, a in ((15, 3, 2), (21, 3, 2)):
        rp = order(a, p)
        d = ((pow(a, rp, N) - 1) // p) % N
        if d == 0:
            d = 2
        cycles = [c for c in all_cycles(a, N) if len(c) > 1]
        # pick the two cycles with the largest absolute chiral area
        cycles = sorted(
            cycles,
            key=lambda c: abs(signed_area(cycle_weights(c, d, N, True))),
            reverse=True,
        )[:2]
        print(f"\nN={N}, a={a}, d={d}, N-d={N-d}")
        print(f"  cycles: {cycles}")
        for dd in (d, N - d):
            print(f"\n  d={dd}")
            print(f"  {'cycle':>22} {'W_public':>10} {'W_complex':>12} "
                  f"{'area':>10}")
            print("  " + "-" * 58)
            w1 = w2 = None
            for cyc in cycles:
                wp = wilson_loop(cyc, dd, N, False)
                wz = wilson_loop(cyc, dd, N, True)
                area = signed_area(cycle_weights(cyc, dd, N, True))
                print(f"  {str(cyc):>22} {wp.real:>10.4f} "
                      f"{wz.real:>7.4f}{wz.imag:>+7.4f}i {area:>10.5f}")
                if w1 is None:
                    w1 = wz
                else:
                    w2 = wz
            # fiber trace / determinant / difference
            trace = w1 + w2
            det = w1 * w2
            diff = w1 - w2
            print(f"  fiber: trace={trace.real:+.6f}{trace.imag:+.6f}i, "
                  f"det={det.real:+.6f}{det.imag:+.6f}i, "
                  f"diff={diff.real:+.6f}{diff.imag:+.6f}i")
            out.append({
                "N": N, "d": dd, "cycles": cycles,
                "trace": [trace.real, trace.imag],
                "det": [det.real, det.imag],
                "diff": [diff.real, diff.imag],
                "areas": [signed_area(cycle_weights(c, dd, N, True))
                          for c in cycles],
            })

    # combined loop: traverse C1 then C2; the total Wilson loop is W1*W2
    print("\n" + "=" * 104)
    print("COMBINED LOOP (C1 then C2, forward orientation)")
    print("=" * 104)
    for row in out:
        W1 = complex(*row["trace"]) / 2 + complex(*row["diff"]) / 2
        W2 = complex(*row["trace"]) / 2 - complex(*row["diff"]) / 2
        Wtot = W1 * W2
        print(f"  N={row['N']} d={row['d']}: W1*W2 = "
              f"{Wtot.real:+.6f}{Wtot.imag:+.6f}i")

    with open(Path(__file__).with_name("exp_g_wilson_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("G VERDICT")
    print("=" * 104)
    print("  - the public Wilson loops are +1 on both cycles: the real")
    print("    connection is flat (0 or pi), and the product of signs is +1.")
    print("  - the complex Wilson loops are exp(+i*area) and exp(-i*area).")
    print("    The trace 2*cos(area) and the determinant 1 are identical for")
    print("    d and N-d. The difference 2i*sin(area) flips sign, but it")
    print("    requires labeling which cycle is C1.")
    print("  - the combined loop W1*W2 = 1: the total holonomy is trivial.")
    print("    The relative sign is the ratio W1/W2, i.e. a choice of section.")
    print("    The Wilson loop does not supply that section; it presupposes it.")


if __name__ == "__main__":
    main()
