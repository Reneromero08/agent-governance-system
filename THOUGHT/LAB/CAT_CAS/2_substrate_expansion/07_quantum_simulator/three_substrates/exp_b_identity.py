#!/usr/bin/env python3
"""
Experiment B (identity check) — why the two-state vector weak value cannot
see the period.

For a permutation U_a: |x> -> |a*x mod N> and pure states |psi>, |phi>:

  A_w = <phi| A |psi> / <phi|psi>

is a ratio of matrix elements. The period r_p is the order of the permutation
on the subgroup <a>; it is a property of the cycle structure, not of a single
matrix element.

Identities checked here:
  1. <psi|U_a^k|psi> = 1 for the uniform pure state, for every k. The uniform
     state is invariant under the permutation, so the weak value is trivial.
  2. Tr(U_a^k)/N = gcd(a^k-1,N)/N. This is the gcd sequence, but it requires
     the maximally mixed state, not a pure two-state vector.
  3. <p|V|uniform>/<p|uniform> = e^{2*pi*i*p/N}, whose order is q = N/p.
     Post-selecting on the factor gives the OTHER factor, not r_p.
  4. <uniform|V|uniform> = 0.
  5. The period r_p only appears in the cycle structure of U_a on <a>, which
     is exactly what the forward gcd map searches.
"""
import json
import math
from math import gcd
from pathlib import Path

import numpy as np


def build_U(a, N):
    U = np.zeros((N, N), dtype=complex)
    for x in range(N):
        U[(a * x) % N, x] = 1.0
    return U


def main():
    print("=" * 96)
    print("EXPERIMENT B — WEAK-VALUE IDENTITIES")
    print("=" * 96)
    out = []
    for N, a in ((15, 2), (21, 2), (35, 2), (77, 2)):
        U = build_U(a, N)
        psi = np.ones(N, dtype=complex) / math.sqrt(N)
        V = np.diag(np.exp(2j * math.pi * np.arange(N) / N))
        print(f"\nN={N} a={a}")
        print(f"  {'k':>3} {'<psi|U^k|psi>':>15} {'Tr(U^k)/N':>11} "
              f"{'gcd(a^k-1,N)/N':>16}")
        print("  " + "-" * 50)
        rows = []
        for k in range(1, 9):
            Uk = np.linalg.matrix_power(U, k)
            aw = np.vdot(psi, Uk @ psi)
            tr = np.trace(Uk).real / N
            g = gcd(pow(a, k, N) - 1, N) / N
            print(f"  {k:>3} {aw.real:>15.6f} {tr:>11.6f} {g:>16.6f}")
            rows.append({"k": k, "weak_uniform": aw.real,
                         "trace_over_N": tr, "gcd_over_N": g})
        # factor post-selection
        p = next(d for d in range(2, N) if N % d == 0)
        q = N // p
        ep = np.zeros(N, dtype=complex); ep[p] = 1.0
        eq = np.zeros(N, dtype=complex); eq[q] = 1.0
        awV_p = np.vdot(ep, V @ psi) / np.vdot(ep, psi)
        awV_q = np.vdot(eq, V @ psi) / np.vdot(eq, psi)
        awV_u = np.vdot(psi, V @ psi)
        print(f"  factor post-selection: p={p} q={q}")
        print(f"    <p|V|uniform>/<p|uniform> = {awV_p:.6f}  "
              f"phase/(2pi) = {np.angle(awV_p)/(2*math.pi):.6f}  "
              f"order = {q}")
        print(f"    <q|V|uniform>/<q|uniform> = {awV_q:.6f}  "
              f"phase/(2pi) = {np.angle(awV_q)/(2*math.pi):.6f}  "
              f"order = {p}")
        print(f"    <uniform|V|uniform> = {awV_u:.3e}")
        out.append({"N": N, "a": a, "rows": rows,
                    "awV_p": [awV_p.real, awV_p.imag],
                    "awV_q": [awV_q.real, awV_q.imag],
                    "awV_uniform": [awV_u.real, awV_u.imag],
                    "p": p, "q": q})

    with open(Path(__file__).with_name("exp_b_identity_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 96)
    print("VERDICT")
    print("=" * 96)
    print("  - <psi|U_a^k|psi> = 1 for every k: the uniform pure state is")
    print("    invariant, so the weak value carries no period information.")
    print("  - Tr(U_a^k)/N is the gcd sequence, but it needs the maximally")
    print("    mixed state, not a pure two-state vector.")
    print("  - post-selecting on p gives e^{2*pi*i*p/N}, whose order is q;")
    print("    post-selecting on q gives order p. Both are circular: the")
    print("    backward state already contains the factor.")
    print("  - the period r_p is a property of the cycle structure, not of a")
    print("    matrix element. Extracting it is the forward search.")


if __name__ == "__main__":
    main()
