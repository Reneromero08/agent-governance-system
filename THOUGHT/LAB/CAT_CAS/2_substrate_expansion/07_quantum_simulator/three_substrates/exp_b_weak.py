#!/usr/bin/env python3
"""
Experiment B — retrocausal / two-state vector weak values.

For small semiprimes, build U_a: |x> -> |a*x mod N>. For forward state |psi>
and backward state <phi|, compute the weak value

    A_w = <phi| A |psi> / <phi|psi>

for A = U_a and A = V = diag(e^{2*pi*i*x/N}).

Also compute the post-selection probability P = |<phi|psi>|^2 and the
sample cost ~ 1/(P*eps^2) to estimate A_w to precision eps.

The question: does any pair with a PUBLIC backward state encode r_p, and
can it be estimated from o(r_p) samples? Pairs that use the factor to build
<phi| are marked circular.
"""
import cmath
import json
import math
from math import gcd
from pathlib import Path

import numpy as np


def order(a, p):
    o = 1
    x = a % p
    while x != 1:
        x = (x * a) % p
        o += 1
    return o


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


def order_fast(a, p):
    o = p - 1
    for q, e in factor_small(p - 1).items():
        for _ in range(e):
            if o % q == 0 and pow(a, o // q, p) == 1:
                o //= q
            else:
                break
    return o


def build_U(a, N):
    U = np.zeros((N, N), dtype=complex)
    for x in range(N):
        U[(a * x) % N, x] = 1.0
    return U


def fourier_state(k, N):
    x = np.arange(N)
    return np.exp(2j * math.pi * k * x / N) / math.sqrt(N)


def subgroup_state(a, N, r):
    H = []
    x = 1
    for _ in range(r):
        H.append(x)
        x = (x * a) % N
    psi = np.zeros(N, dtype=complex)
    for h in H:
        psi[h] = 1.0 / math.sqrt(r)
    return psi


def phase_order(z, max_t=10000, tol=1e-7):
    """Smallest t with z^t ~ 1, or None."""
    if abs(z) < 1e-12:
        return None
    w = 1 + 0j
    for t in range(1, max_t + 1):
        w *= z
        if abs(w - 1) < tol:
            return t
    return None


def weak_value(phi, A, psi):
    num = np.vdot(phi, A @ psi)
    den = np.vdot(phi, psi)
    if abs(den) < 1e-12:
        return None, abs(den) ** 2
    return num / den, abs(den) ** 2


def run_N(N, p, q, a):
    rp, rq = order_fast(a, p), order_fast(a, q)
    r = rp * rq // gcd(rp, rq)
    U = build_U(a, N)
    V = np.diag(np.exp(2j * math.pi * np.arange(N) / N))

    x = np.arange(N)
    psi_uniform = np.ones(N, dtype=complex) / math.sqrt(N)
    psi_zero = np.zeros(N, dtype=complex); psi_zero[0] = 1.0
    psi_H = subgroup_state(a, N, r)
    rng = np.random.default_rng(7)
    psi_rand = rng.normal(size=N) + 1j * rng.normal(size=N)
    psi_rand /= np.linalg.norm(psi_rand)

    phis = {
        "p (factor)": np.eye(N, dtype=complex)[p],
        "q (factor)": np.eye(N, dtype=complex)[q],
        "k=0": fourier_state(0, N),
        "k=1": fourier_state(1, N),
        "k=2": fourier_state(2, N),
        "uniform": psi_uniform,
        "random": (lambda z: z / np.linalg.norm(z))(
            np.random.default_rng(11).normal(size=N)
            + 1j * np.random.default_rng(12).normal(size=N)),
    }
    psis = {
        "uniform": psi_uniform,
        "zero": psi_zero,
        "H": psi_H,
        "random": psi_rand,
    }

    rows = []
    for pname, phi in phis.items():
        for sname, psi in psis.items():
            for opname, A in (("U_a", U), ("V", V)):
                aw, prob = weak_value(phi, A, psi)
                cost = (1.0 / (prob * 0.01)) if prob > 1e-15 else float("inf")
                circ = pname in ("p (factor)", "q (factor)")
                order_aw = phase_order(aw) if aw is not None else None
                rows.append({
                    "N": N, "p": p, "q": q, "a": a, "r_p": rp, "r_q": rq,
                    "phi": pname, "psi": sname, "op": opname,
                    "A_w": None if aw is None else [aw.real, aw.imag],
                    "abs_A_w": None if aw is None else abs(aw),
                    "prob": prob, "cost": cost, "circular": circ,
                    "order_A_w": order_aw,
                    "encodes_rp": order_aw == rp,
                })
    return {"N": N, "p": p, "q": q, "a": a, "r_p": rp, "r_q": rq, "r": r,
            "rows": rows}


def main():
    print("=" * 108)
    print("EXPERIMENT B — TWO-STATE VECTOR WEAK VALUES")
    print("=" * 108)
    cases = [(15, 3, 5, 2), (21, 3, 7, 2), (35, 5, 7, 2), (77, 7, 11, 2)]
    out = []
    for N, p, q, a in cases:
        res = run_N(N, p, q, a)
        out.append(res)
        print(f"\nN={N} = {p}*{q}, a={a}, r_p={res['r_p']}, r_q={res['r_q']}, r={res['r']}")
        print(f"  {'phi':>12} {'psi':>9} {'op':>4} {'|A_w|':>9} {'P':>10} "
              f"{'log10 cost':>11} {'order':>7} {'circ':>5} {'r_p?':>5}")
        print("  " + "-" * 88)
        # print the interesting rows: nonzero prob and finite A_w
        for row in res["rows"]:
            if row["A_w"] is None or row["prob"] < 1e-12:
                continue
            cost = row["cost"]
            logc = math.log10(cost) if cost < float("inf") else float("inf")
            print(f"  {row['phi']:>12} {row['psi']:>9} {row['op']:>4} "
                  f"{row['abs_A_w']:>9.4f} {row['prob']:>10.2e} "
                  f"{logc:>11.1f} {str(row['order_A_w']):>7} "
                  f"{str(row['circular']):>5} {str(row['encodes_rp']):>5}")

    with open(Path(__file__).with_name("exp_b_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    # summary: any non-circular pair with order == r_p and cost < r_p?
    print("\n" + "=" * 108)
    print("SUMMARY: non-circular rows whose weak-value order equals r_p")
    print("=" * 108)
    hits = []
    for res in out:
        for row in res["rows"]:
            if (not row["circular"] and row["encodes_rp"]
                    and row["cost"] < res["r_p"]):
                hits.append(row)
    if hits:
        for row in hits:
            print(f"  N={row['N']} phi={row['phi']} psi={row['psi']} "
                  f"op={row['op']} order={row['order_A_w']} cost={row['cost']:.1f}")
    else:
        print("  none. Every weak value that carries the period order uses the")
        print("  factor state (circular), or the public-state weak values have")
        print("  order 1/N and no r_p content.")


if __name__ == "__main__":
    main()
