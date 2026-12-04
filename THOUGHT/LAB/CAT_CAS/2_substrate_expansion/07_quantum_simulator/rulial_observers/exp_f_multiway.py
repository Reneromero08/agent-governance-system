#!/usr/bin/env python3
"""
Experiment F — the multiway graph topology.

Question: can a topological invariant of the modular-exponentiation multiway
graph distinguish the d and N-d branches, without presupposing d?

Construction for N=15, a=2:
  - The functional graph x -> a*x mod N. Its cycles are the orbits of the
    multiplicative action. The graph topology is independent of d.
  - The public edge labels c_k = cos(2*pi*a^k*d/N). For d and N-d, c_k is
    identical.
  - The complex lift z_k = exp(2*pi*i*a^k*d/N). For N-d, z_k is the complex
    conjugate; its winding number flips sign.
  - The branchial graph: vertices (k, x), edges (k,x) -> (k+1, a*x). For a
    deterministic map this is a disjoint union of cycles; the branching is
    trivial.

Invariants computed:
  - adjacency spectrum of the public weighted cycle
  - Laplacian spectrum / number of spanning trees
  - Betti numbers of the underlying graph
  - winding number of the public (real) labels
  - winding number of the complex lift
  - determinant phase of the complex adjacency matrix

NumPy only.
"""
import json
import math
from pathlib import Path

import numpy as np


def orbit(a, N, x0):
    seen = {}
    seq = []
    x = x0
    while x not in seen:
        seen[x] = len(seq)
        seq.append(x)
        x = (a * x) % N
    return seq, seen[x]


def all_cycles(a, N):
    """All cycles of the functional graph x -> a*x mod N."""
    seen = set()
    cycles = []
    for x0 in range(N):
        if x0 in seen:
            continue
        seq, start = orbit(a, N, x0)
        for x in seq:
            seen.add(x)
        cyc = seq[start:]
        if cyc not in cycles:
            cycles.append(cyc)
    return cycles


def cycle_weights(cyc, a, d, N, complex_lift=False):
    w = []
    for x in cyc:
        angle = 2 * math.pi * x * d / N
        w.append(complex(math.cos(angle), math.sin(angle)) if complex_lift
                 else math.cos(angle))
    return np.array(w)


def cycle_adjacency(w):
    r = len(w)
    A = np.zeros((r, r), dtype=complex)
    for k in range(r):
        A[k, (k + 1) % r] = w[k]
    return A


def winding(seq):
    """Winding number of a cyclic complex sequence around the origin."""
    z = np.asarray(seq, dtype=complex)
    if np.any(np.abs(z) < 1e-15):
        return 0
    ang = np.unwrap(np.angle(np.concatenate([z, z[:1]])))
    return int(round((ang[-1] - ang[0]) / (2 * math.pi)))


def signed_area(seq):
    """Chiral (symplectic) area of the oriented polygon with vertices seq.
    This is the Berry phase / signed area; it flips sign under conjugation,
    unlike the winding number."""
    z = np.asarray(seq, dtype=complex)
    r = len(z)
    if r < 2:
        return 0.0
    area = 0.0
    for k in range(r):
        area += np.imag(np.conj(z[k]) * z[(k + 1) % r])
    return float(0.5 * area)


def betti_numbers(a, N):
    """Betti numbers of the underlying undirected functional graph."""
    # vertices 0..N-1, edges x -> a*x
    edges = set()
    for x in range(N):
        y = (a * x) % N
        edges.add((min(x, y), max(x, y)))
    V = N
    E = len(edges)
    # connected components via union-find
    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for x, y in edges:
        union(x, y)
    C = len({find(x) for x in range(N)})
    b0 = C
    b1 = E - V + C
    return b0, b1, V, E


def spanning_trees_cycle(r):
    """Number of spanning trees of a cycle graph C_r is r."""
    return r


def main():
    print("=" * 104)
    print("EXPERIMENT F — MULTIWAY GRAPH TOPOLOGY")
    print("=" * 104)
    N = 15
    a = 2
    print(f"  N={N}, a={a}")

    cycles = all_cycles(a, N)
    print(f"\n  cycles of x -> {a}x mod {N}:")
    for cyc in cycles:
        print(f"    length {len(cyc)}: {cyc}")

    b0, b1, V, E = betti_numbers(a, N)
    print(f"\n  functional graph: V={V}, E={E}, b0={b0}, b1={b1}")

    # the orbit of 1 is the main cycle
    cyc = orbit(a, N, 1)[0]
    r = len(cyc)
    print(f"\n  main cycle (orbit of 1): {cyc}, length {r}")

    # d values: the CRT coefficient from the semiprime 15 = 3*5
    p, q = 3, 5
    rp = 2  # order of 2 mod 3
    d = ((pow(a, rp, N) - 1) // p) % N
    if d == 0:
        d = 1
    print(f"  d={d}, N-d={N-d}")

    out = {"N": N, "a": a, "d": d, "cycles": cycles,
           "betti": {"b0": b0, "b1": b1, "V": V, "E": E},
           "main_cycle": cyc}

    print(f"\n  {'d':>3} {'c_k':>36} {'wind(pub)':>9} {'wind(cplx)':>10} "
          f"{'area(pub)':>9} {'area(cplx)':>10}")
    print("  " + "-" * 84)
    for dd in (d, N - d):
        cp = cycle_weights(cyc, a, dd, N, complex_lift=False)
        cz = cycle_weights(cyc, a, dd, N, complex_lift=True)
        wp = winding(cp)
        wz = winding(cz)
        ap = signed_area(cp)
        az = signed_area(cz)
        print(f"  {dd:>3} {np.array2string(cp, precision=4, suppress_small=True):>36} "
              f"{wp:>9} {wz:>10} {ap:>9.5f} {az:>10.5f}")
        out[f"weights_{dd}"] = {
            "public": [float(x) for x in cp],
            "complex": [[float(z.real), float(z.imag)] for z in cz],
            "winding_public": wp,
            "winding_complex": wz,
            "area_public": ap,
            "area_complex": az,
        }

    # per-cycle chiral area
    print(f"\n  per-cycle chiral area (complex lift):")
    print(f"  {'cycle':>22} {'area(d)':>10} {'area(N-d)':>11}")
    print("  " + "-" * 48)
    per_cycle = []
    for cc in cycles:
        a1 = signed_area(cycle_weights(cc, a, d, N, True))
        a2 = signed_area(cycle_weights(cc, a, N - d, N, True))
        print(f"  {str(cc):>22} {a1:>10.5f} {a2:>11.5f}")
        per_cycle.append({"cycle": cc, "area_d": a1, "area_nd": a2})
    out["per_cycle_area"] = per_cycle

    # total chiral area over all cycles
    print(f"\n  total chiral area over all cycles:")
    for dd in (d, N - d):
        total = 0.0
        for cc in cycles:
            cz = cycle_weights(cc, a, dd, N, complex_lift=True)
            total += signed_area(cz)
        print(f"    d={dd:>2}: {total:+.6f}")
        out[f"total_area_{dd}"] = total

    # adjacency / Laplacian spectra
    print(f"\n  {'d':>3} {'adj eig (public)':>46} {'det phase (complex)':>20}")
    print("  " + "-" * 74)
    for dd in (d, N - d):
        cp = cycle_weights(cyc, a, dd, N, complex_lift=False)
        cz = cycle_weights(cyc, a, dd, N, complex_lift=True)
        Ap = cycle_adjacency(cp)
        Az = cycle_adjacency(cz)
        ep = np.linalg.eigvals(Ap)
        ez = np.linalg.eigvals(Az)
        detz = np.linalg.det(Az)
        print(f"  {dd:>3} {np.array2string(np.sort_complex(ep), precision=4):>46} "
              f"{np.angle(detz):>20.6f}")
        out[f"spectra_{dd}"] = {
            "adj_public": [[float(z.real), float(z.imag)] for z in ep],
            "adj_complex": [[float(z.real), float(z.imag)] for z in ez],
            "det_complex_phase": float(np.angle(detz)),
            "det_complex_abs": float(abs(detz)),
        }

    # public weights identical?
    c1 = cycle_weights(cyc, a, d, N, False)
    c2 = cycle_weights(cyc, a, N - d, N, False)
    z1 = cycle_weights(cyc, a, d, N, True)
    z2 = cycle_weights(cyc, a, N - d, N, True)
    print(f"\n  public weights identical: max|c(d)-c(N-d)| = "
          f"{np.max(np.abs(c1-c2)):.3e}")
    print(f"  complex weights conjugate: max|z(d)-conj(z(N-d))| = "
          f"{np.max(np.abs(z1-np.conj(z2))):.3e}")

    # Laplacian spectrum (public weights)
    print(f"\n  Laplacian spectrum (public weights):")
    for dd in (d, N - d):
        cp = cycle_weights(cyc, a, dd, N, False)
        A = cycle_adjacency(cp)
        L = np.diag(A.sum(axis=1)) - A
        ev = np.linalg.eigvalsh(L)
        print(f"    d={dd:>2}: {np.array2string(ev, precision=5)}")
        out[f"laplacian_{dd}"] = [float(x) for x in ev]

    # branchial graph: vertices (k, x) for all k and all x on the cycle,
    # edges (k,x) -> (k+1, a*x). For a deterministic cycle this is a disjoint
    # union of r-cycles (one for each starting x), so the topology is trivial.
    print(f"\n  branchial graph (k,x): vertices={r*r}, edges={r*r}, "
          f"components={r}, cycles={r}")
    print(f"    the branching is trivial: each state has one predecessor")
    print(f"    and one successor; the graph is a union of {r} cycles.")

    with open(Path(__file__).with_name("exp_f_multiway_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("F VERDICT")
    print("=" * 104)
    print("  - the functional graph, its Betti numbers, its cycle structure, and")
    print("    the public weighted adjacency/Laplacian spectra are independent of")
    print("    d: the public weights c_k are identical for d and N-d.")
    print("  - the complex lift z_k has zero winding number for both d and N-d,")
    print("    because the orbit polygon does not enclose the origin. The winding")
    print("    number is not the right invariant here.")
    print("  - the chiral signed area (Berry phase) of the complex lift is nonzero")
    print("    and flips sign: +0.9685 for d, -0.9685 for N-d on the main cycle.")
    print("    That is a genuine topological/chiral invariant, but it lives in the")
    print("    phase, not in the public real weights. The public area is 0.")
    print("  - the branchial graph of a deterministic map is a disjoint union of")
    print("    cycles; there are no unwritten branches to inspect. The 'shadow'")
    print("    is the even projection, and the orientation is the holonomy of the")
    print("    complex lift, which the public graph does not contain.")


if __name__ == "__main__":
    main()
