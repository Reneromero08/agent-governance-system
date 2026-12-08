"""Experiment B: coupling-point replication at a second L and a second n.

FRAME: calibration

Pre-registered in PREREGISTRATION_ABCDE.md.

Cells: n=128/L=96 and n=256/L=160, k=1 versus k=48, 20 seeds, T=600, h=0.002,
random init in [-0.01, 0.01]. In every cell: edges = n, rank = n-1, exactly 2
solutions, 2-core = L.

Construction: cycle on L nodes; the n-L tree nodes attach to k distinct cycle nodes,
round-robin. k controls the number of coupling points and nothing else.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E_B_coupling_replication.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# --- CAT_CAS post-refactor path resolver (Pass 2) ---
def _cat_cas_paths():
    for _p in Path(__file__).resolve().parents:
        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():
            if str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            break
    from _lib.paths import cat_cas_root as _cc_root, repo_root as _repo_root, resolve_path as _resolve_path
    return _cc_root, _repo_root, _resolve_path
_cc_root, _repo_root, _resolve_path = _cat_cas_paths()


HERE = Path(__file__).resolve().parent
REPO = _repo_root()
sys.path.insert(0, str(HERE))
sys.path.insert(
    0,
    str(REPO) + "/"
    "THOUGHT/LAB/CAT_CAS/baselines/b08_phase_bm_reference/phase6_construct_terminus/"
    "14_noncollapse_frontier",
)

from vector_flow import VecParams, arrays, accepts, max_violation, step  # noqa: E402
from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    xor_edge_clauses,
)

H = 0.002
T_MAX = 600.0
SEEDS = 20
CELLS = ((128, 96), (256, 160))
KS = (1, 48)


def build(n, L, k, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    cyc = order[:L]
    rest = order[L:]
    edges = [(int(cyc[i]), int(cyc[(i + 1) % L])) for i in range(L)]
    hubs = [int(cyc[(j * (L // k)) % L]) for j in range(k)]
    for j, node in enumerate(rest):
        edges.append((int(node), hubs[j % k]))
    holo = ConstraintHolo.build(
        tuple(f"x{i}" for i in range(n)),
        tuple(c for a, b in edges for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)))
    return holo, edges


def gf2_rank(n, edges):
    basis = {}
    for a, b in edges:
        m = (1 << a) | (1 << b)
        while m:
            t = m.bit_length() - 1
            if t in basis:
                m ^= basis[t]
            else:
                basis[t] = m
                break
    return len(basis)


def core2(n, edges):
    deg = [0] * n
    inc = [[] for _ in range(n)]
    for i, (a, b) in enumerate(edges):
        deg[a] += 1
        deg[b] += 1
        inc[a].append(i)
        inc[b].append(i)
    alive = [True] * n
    dead = [False] * len(edges)
    st = [v for v in range(n) if deg[v] <= 1]
    while st:
        v = st.pop()
        if not alive[v] or deg[v] > 1:
            continue
        alive[v] = False
        for ci in inc[v]:
            if dead[ci]:
                continue
            dead[ci] = True
            for u in edges[ci]:
                if u != v and alive[u]:
                    deg[u] -= 1
                    if deg[u] <= 1:
                        st.append(u)
    return sum(alive)


def run(holo, seed):
    idx, sgn = arrays(holo)
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, len(holo.variables))
    sh = np.ones(len(holo.clauses))
    lo = np.ones(len(holo.clauses))
    p = VecParams()
    cap = int(T_MAX / H)
    for k in range(cap + 1):
        if max_violation(idx, sgn, v) < 0.5 and accepts(idx, sgn, v):
            return k, True
        v, sh, lo = step(idx, sgn, v, sh, lo, p, H)
    return cap, False


def wilson(k, m, z=1.959963985):
    import math
    if m == 0:
        return 0.0, 1.0
    pp = k / m
    d = 1 + z * z / m
    c = (pp + z * z / (2 * m)) / d
    hw = z * math.sqrt(pp * (1 - pp) / m + z * z / (4 * m * m)) / d
    return max(0.0, c - hw), min(1.0, c + hw)


def fisher(a, b, c, d):
    from math import comb
    n = a + b + c + d
    r1 = a + b
    c1 = a + c
    if n == 0:
        return 1.0

    def p(k):
        return comb(c1, k) * comb(n - c1, r1 - k) / comb(n, r1)

    o = p(a)
    lo = max(0, r1 - (n - c1))
    hi = min(r1, c1)
    return sum(p(k) for k in range(lo, hi + 1) if p(k) <= o * (1 + 1e-9))


def main():
    out = {"h": H, "t_max": T_MAX, "seeds": SEEDS, "rows": []}
    print(f"T={T_MAX}, h={H}, {SEEDS} seeds, random init |v|<=0.01")
    print(f"{'n':>5} {'L':>5} {'k':>4} {'edges':>6} {'rank':>5} {'core':>5} "
          f"{'solved':>8} {'p':>6} {'95% CI':>14}")
    for n, L in CELLS:
        res = {}
        for k in KS:
            oks = []
            edges = None
            for s in range(SEEDS):
                holo, edges = build(n, L, k, seed=777 + 977 * s + n + k)
                st, ok = run(holo, seed=555 + 131 * s + n + k)
                oks.append(ok)
            kk = sum(oks)
            lo, hi = wilson(kk, len(oks))
            r = gf2_rank(n, edges)
            print(f"{n:>5} {L:>5} {k:>4} {len(edges):>6} {r:>5} "
                  f"{core2(n, edges):>5} {kk:>3}/{len(oks):<3} {kk/len(oks):>6.2f} "
                  f"[{lo:.2f},{hi:.2f}]", flush=True)
            res[k] = (kk, len(oks), [lo, hi])
            out["rows"].append({"n": n, "L": L, "k": k, "edges": len(edges),
                                "rank": r, "core": core2(n, edges),
                                "solved": kk, "trials": len(oks),
                                "p": kk / len(oks), "ci95": [lo, hi]})
        fp = fisher(res[1][0], res[1][1] - res[1][0],
                    res[48][0], res[48][1] - res[48][0])
        print(f"      Fisher k=1 vs k=48: p = {fp:.4f}", flush=True)
        out["rows"][-2]["fisher_vs_k48"] = fp
    (HERE / "E_B_coupling_replication.json").write_text(json.dumps(out, indent=2))
    print("\nwrote E_B_coupling_replication.json")


if __name__ == "__main__":
    main()
