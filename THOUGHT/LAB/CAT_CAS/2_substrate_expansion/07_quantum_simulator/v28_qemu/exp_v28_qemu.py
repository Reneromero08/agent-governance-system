#!/usr/bin/env python3
"""
Experiment V28 - is the QEMU the phase machine?

The proposal: the V11 dual-rail carrier (96x96 density matrix) is a non-abelian
quantum system running on classical silicon; since it holds a coherent state
polynomially (V14) and the cross-Kerr is non-abelian (V1), it can perform the
phase estimation that Shor uses to sample the spectrum.

Three claims to test:

  A  the cross-Kerr interaction is non-abelian
  B  the state Shor's phase estimation needs is polynomially representable,
     so the V11 carrier can hold it
  C  simulating phase estimation beats the classical spectral method

Plus a dimension audit of the V11 carrier against the register Shor needs.

Everything here is classical simulation. No quantum hardware is involved and
none is claimed.
"""
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v25_phase_space"))

from exp_v25_phase_space import true_order  # noqa: E402

OUT = HERE / "exp_v28_qemu_results.json"


# --------------------------------------------------------------------------
# A. is cross-Kerr non-abelian?
# --------------------------------------------------------------------------
def cross_kerr_commutator(modes=4, cutoff=8):
    """H_ij = n_i n_j on a truncated multi-mode Fock space."""
    dim = cutoff ** modes
    n = [np.arange(cutoff) for _ in range(modes)]

    def number_op(i):
        shape = [1] * modes
        shape[i] = cutoff
        return n[i].reshape(shape)

    def embed(arr):
        return arr.reshape(-1)

    def H(i, j):
        return embed(number_op(i) * number_op(j))

    H01 = H(0, 1)
    H23 = H(2, 3)
    H12 = H(1, 2)
    c1 = float(np.max(np.abs(H01 * H23 - H23 * H01)))
    c2 = float(np.max(np.abs(H01 * H12 - H12 * H01)))
    # the generators are diagonal, so every commutator vanishes
    return {"dim": dim, "modes": modes, "cutoff": cutoff,
            "[n0n1, n2n3]": c1, "[n0n1, n1n2]": c2,
            "abelian": bool(c1 == 0.0 and c2 == 0.0)}


# --------------------------------------------------------------------------
# B. the state Shor needs: size in each representation
# --------------------------------------------------------------------------
def shor_state_sizes(N, a):
    """Compare the computational-basis size with the function-graph size."""
    r = true_order(a, N)
    n_bits = max(1, (N - 1).bit_length())
    t = 2 * n_bits
    values = {}
    x = 1
    for _ in range(1 << t):
        values[x] = values.get(x, 0) + 1
        x = (x * a) % N
    distinct = len(values)
    return {
        "N": N, "a": a, "r": r, "t_qubits": t,
        "computational_amplitudes": 1 << t,
        "distinct_work_values": distinct,
        "graph_entries": (1 << t),
        "schmidt_rank": distinct,
        "graph_is_polynomial": distinct <= N,
    }


# --------------------------------------------------------------------------
# C. honest simulation of Shor phase estimation
# --------------------------------------------------------------------------
def shor_phase_estimation(N, a, t=None, shots=8, seed=0):
    """Simulate the circuit: H^t, controlled mod-exp, inverse QFT, measure.

    The joint state is sum_x |x>|a^x mod N> / sqrt(2^t). The reduced
    distribution on the first register is computed exactly: group x by the
    work value, FFT each indicator, and add the squared magnitudes.
    """
    rng = np.random.default_rng(seed)
    if t is None:
        t = 2 * max(1, (N - 1).bit_length())
    M = 1 << t
    t0 = time.perf_counter()
    vals = np.empty(M, dtype=np.int64)
    x = 1
    for i in range(M):
        vals[i] = x
        x = (x * a) % N
    prep = time.perf_counter() - t0

    t1 = time.perf_counter()
    marg = np.zeros(M, dtype=float)
    for y in np.unique(vals):
        ind = (vals == y).astype(float)
        spec = np.fft.fft(ind)
        marg += np.abs(spec) ** 2
    marg /= marg.sum()
    fft_time = time.perf_counter() - t1

    probs = marg
    results = []
    for _ in range(shots):
        k = int(rng.choice(M, p=probs))
        den = Fraction(k, M).limit_denominator(N).denominator
        results.append({"k": k, "den": den})
    total = time.perf_counter() - t0
    return {
        "N": N, "a": a, "t": t, "amplitudes": M,
        "prep_seconds": prep, "fft_seconds": fft_time,
        "total_seconds": total, "shots": results,
        "distinct_work_values": int(len(np.unique(vals))),
    }


def factor_from_candidates(N, cands):
    for r in cands:
        if r and r % 2 == 0:
            g = math.gcd(pow(2, r // 2, N) - 1, N)
            if 1 < g < N:
                return g
    return None


# --------------------------------------------------------------------------
def main():
    print("=" * 104)
    print("EXPERIMENT V28 - IS THE QEMU THE PHASE MACHINE?")
    print("=" * 104)
    out = {}

    # A
    print("\n  A. is the cross-Kerr interaction non-abelian?")
    ca = cross_kerr_commutator(modes=4, cutoff=8)
    print(f"     truncated space: {ca['modes']} modes, cutoff {ca['cutoff']}, "
          f"dim {ca['dim']}")
    print(f"     max |[n0n1, n2n3]| = {ca['[n0n1, n2n3]']:.3e}")
    print(f"     max |[n0n1, n1n2]| = {ca['[n0n1, n1n2]']:.3e}")
    print(f"     abelian: {ca['abelian']}")
    print("     cross-Kerr is non-Gaussian but its generator n_i n_j is")
    print("     diagonal, so all cross-Kerr unitaries commute.")
    out["A"] = ca

    # B
    print("\n  B. size of the state Shor's phase estimation needs")
    print(f"     {'N':>6} {'r':>4} {'t':>3} {'2^t amplitudes':>15} "
          f"{'distinct values':>16} {'Schmidt rank':>13}")
    print("     " + "-" * 62)
    rows = []
    for N in (15, 21, 35, 55, 77, 91):
        b = shor_state_sizes(N, 2)
        rows.append(b)
        print(f"     {N:>6} {b['r']:>4} {b['t_qubits']:>3} "
              f"{b['computational_amplitudes']:>15} "
              f"{b['distinct_work_values']:>16} {b['schmidt_rank']:>13}")
    print("     the Schmidt rank is r, so a compact representation is")
    print("     polynomial -- but writing it down needs a^x for every x.")
    out["B"] = rows

    # C
    print("\n  C. simulated Shor phase estimation (classical, exact)")
    print(f"     {'N':>6} {'t':>3} {'amps':>9} {'prep s':>8} {'fft s':>8} "
          f"{'dens':>12} {'factor':>7}")
    print("     " + "-" * 60)
    rows = []
    for N in (15, 21, 35, 55, 77, 91):
        r = shor_phase_estimation(N, 2, shots=6, seed=7)
        dens = sorted({s["den"] for s in r["shots"]})
        f = factor_from_candidates(N, dens)
        print(f"     {N:>6} {r['t']:>3} {r['amplitudes']:>9} "
              f"{r['prep_seconds']:>8.4f} {r['fft_seconds']:>8.4f} "
              f"{str(dens):>12} {str(f):>7}")
        r["densities"] = dens
        r["factor"] = f
        rows.append(r)
    out["C"] = [{k: v for k, v in r.items() if k != "shots"} for r in rows]

    # D
    print("\n  D. cost of simulating phase estimation against the alternatives")
    print(f"     {'N':>6} {'QPE amps':>10} {'QPE work':>12} "
          f"{'FFT M_min':>11} {'rho':>8} {'QPE/FFT':>9} {'QPE/rho':>10}")
    print("     " + "-" * 72)
    rows = []
    for b in out["C"]:
        N = b["N"]
        qpe = b["amplitudes"]
        qpe_work = qpe * max(1, math.log2(qpe))
        fft_m = N ** 1.516
        rho_ops = math.sqrt(math.isqrt(N))
        print(f"     {N:>6} {qpe:>10} {qpe_work:>12.3e} "
              f"{fft_m:>11.3e} {rho_ops:>8.0f} "
              f"{qpe / fft_m:>9.2f} {qpe / rho_ops:>10.3e}")
        rows.append({"N": N, "qpe_amplitudes": qpe, "qpe_work": qpe_work,
                     "fft_M": fft_m, "rho_ops": rho_ops,
                     "qpe_over_fft": qpe / fft_m,
                     "qpe_over_rho": qpe / rho_ops})
    out["D"] = rows

    # E
    print("\n  E. V11 carrier audit")
    hilbert = 96                      # a 96-level system: one dual-rail qudit
    cells = hilbert * hilbert         # density matrix entries
    print(f"     V11 Hilbert dimension: {hilbert} "
          f"({math.log2(hilbert):.2f} qubits equivalent)")
    print(f"     V11 density-matrix cells: {cells}")
    print(f"     {'N':>6} {'t':>3} {'Hilbert dim':>12} {'density cells':>15} "
          f"{'dim shortfall':>14}")
    print("     " + "-" * 56)
    audit = []
    for N in (15, 21, 35, 55, 77, 91, 143, 2021):
        n_bits = max(1, (N - 1).bit_length())
        t = 2 * n_bits
        need_dim = 1 << t
        need_cells = need_dim * need_dim
        print(f"     {N:>6} {t:>3} {need_dim:>12} {need_cells:>15.3e} "
              f"{need_dim / hilbert:>14.1f}")
        audit.append({"N": N, "t": t, "needed_dim": need_dim,
                      "needed_cells": need_cells,
                      "dim_shortfall": need_dim / hilbert})
    out["E"] = {"hilbert_dim": hilbert, "log2_hilbert": math.log2(hilbert),
                "cells": cells, "audit": audit}

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\n  wrote {OUT}")


if __name__ == "__main__":
    main()
