"""Four experiments requested in order. Each is independent; results stream.

FRAME: calibration

E1  L=2 vs L=3 at 30 seeds, n=128, to settle the doubled-edge question.
    Pre-registered effect size: a difference of 0.20 in p is the smallest that
    changes the conclusion. At 30 per arm, a 0.50 vs 0.70 gap gives power ~0.63
    and a 0.50 vs 0.90 gap gives power > 0.99, so a null here is only informative
    against large gaps. Stated up front so the result cannot be over-read.

E2  Finer L grid and a fourth size (n=512), T_MAX=400, to locate the exponent.

E3  Tree shape at fixed L=64, n=128: a single path (one leaf) versus a star
    (64 leaves). Separates escape volume from escape routes.

E4  Random 3-body XORSAT at n=128, five densities, with the hypergraph 2-core
    fraction. NOT a controlled construction: density and rigid fraction co-vary,
    so this is an arity probe, not a matched comparison.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/four_experiments.py
"""
from __future__ import annotations

import json
import math
import random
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
from constraint_relational_trace_v1.constraint_holo import (  # noqa: E402
    ClauseRelation, ConstraintHolo, Literal,
)
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    xor_edge_clauses,
)

H = 0.002
SCALE = 0.01


def fisher(a, b, c, d):
    from math import comb
    n = a + b + c + d
    r1 = a + b
    c1 = a + c
    if n == 0:
        return 1.0

    def p(k):
        return comb(c1, k) * comb(n - c1, r1 - k) / comb(n, r1)

    obs = p(a)
    lo = max(0, r1 - (n - c1))
    hi = min(r1, c1)
    return sum(p(k) for k in range(lo, hi + 1) if p(k) <= obs * (1 + 1e-9))


def wilson(k, m, z=1.959963985):
    if m == 0:
        return 0.0, 1.0
    pp = k / m
    d = 1 + z * z / m
    c = (pp + z * z / (2 * m)) / d
    hw = z * math.sqrt(pp * (1 - pp) / m + z * z / (4 * m * m)) / d
    return max(0.0, c - hw), min(1.0, c + hw)


def run(holo, h, init_seed, scale, t_max):
    idx, sgn = arrays(holo)
    rng = np.random.default_rng(init_seed)
    v = rng.uniform(-scale, scale, len(holo.variables))
    sh = np.ones(len(holo.clauses))
    lo = np.ones(len(holo.clauses))
    p = VecParams()
    cap = int(t_max / h)
    for k in range(cap + 1):
        if max_violation(idx, sgn, v) < 0.5 and accepts(idx, sgn, v):
            return k, True
        v, sh, lo = step(idx, sgn, v, sh, lo, p, h)
    return cap, False


def graph_holo(n, edges):
    return ConstraintHolo.build(
        tuple(f"x{i}" for i in range(n)),
        tuple(c for a, b in edges for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)),
    )


def build_cycle_forest(n, L, seed):
    rng = random.Random(seed)
    names = list(range(n))
    rng.shuffle(names)
    edges = []
    cyc = names[:L]
    rng.shuffle(cyc)
    for i in range(L):
        edges.append((cyc[i], cyc[(i + 1) % L]))
    for j in range(L, n):
        edges.append((names[j], names[rng.randrange(j)]))
    return edges


def build_shape(n, L, kind, seed):
    """cycle of length L, then a path or a star on the remaining nodes."""
    rng = random.Random(seed)
    names = list(range(n))
    rng.shuffle(names)
    cyc = names[:L]
    rng.shuffle(cyc)
    edges = [(cyc[i], cyc[(i + 1) % L]) for i in range(L)]
    rest = names[L:]
    if kind == "path":
        edges.append((rest[0], cyc[0]))
        for a, b in zip(rest, rest[1:]):
            edges.append((b, a))
    else:                                   # star
        for v in rest:
            edges.append((v, cyc[0]))
    return edges


def gf2_rank(n, edges):
    basis = {}
    for a, b in edges:
        mask = (1 << a) | (1 << b)
        while mask:
            top = mask.bit_length() - 1
            if top in basis:
                mask ^= basis[top]
            else:
                basis[top] = mask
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


def xorsat3(n, alpha, seed):
    """random 3-body XORSAT as exact 3-CNF, plus hypergraph 2-core fraction."""
    rng = random.Random(seed)
    m = int(round(alpha * n))
    cons = []
    basis = {}
    inconsistent = False
    clauses = []
    names = [f"v{i}" for i in range(n)]
    for _ in range(m):
        a, b, c = rng.sample(range(n), 3)
        par = rng.randint(0, 1)
        cons.append((a, b, c))
        for bits in range(8):
            x, y, z = (bits >> 2) & 1, (bits >> 1) & 1, bits & 1
            if (x ^ y ^ z) == par:
                continue
            clauses.append(ClauseRelation((
                Literal(names[a], x == 0), Literal(names[b], y == 0),
                Literal(names[c], z == 0))))
        mask = (1 << a) | (1 << b) | (1 << c)
        q = par
        while mask:
            top = mask.bit_length() - 1
            if top in basis:
                bm, bp = basis[top]
                mask ^= bm
                q ^= bp
            else:
                basis[top] = (mask, q)
                break
        if mask == 0 and q == 1:
            inconsistent = True
    rank = len(basis)
    # hypergraph 2-core over variables
    deg = [0] * n
    inc = [[] for _ in range(n)]
    for i, (a, b, c) in enumerate(cons):
        for v in (a, b, c):
            deg[v] += 1
            inc[v].append(i)
    alive = [True] * n
    dead = [False] * len(cons)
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
            for u in cons[ci]:
                if u != v and alive[u]:
                    deg[u] -= 1
                    if deg[u] <= 1:
                        st.append(u)
    return (ConstraintHolo.build(tuple(names), tuple(clauses)),
            {"sat": not inconsistent, "rank": rank,
             "solutions": 0 if inconsistent else 2 ** (n - rank),
             "core_frac": sum(alive) / n})


def main():
    out = {}

    # ---------------- E1 ----------------
    print("=== E1  L=2 vs L=3, n=128, 30 seeds, T=600 ===", flush=True)
    print("pre-registered: a 0.20 difference in p is the smallest that changes the",
          flush=True)
    print("conclusion; 30/arm has power ~0.63 for 0.50 vs 0.70 and >0.99 for 0.50 vs 0.90",
          flush=True)
    e1 = {}
    for L in (2, 3):
        oks = []
        for s in range(30):
            if L == 2:
                # tree on all nodes, plus one duplicated edge: m=n, rank n-1,
                # 2 solutions, 2-core = 2. Must match finer_L_sweep's L=2 cell.
                rr = random.Random(90001 + 977 * s)
                nm = list(range(128))
                rr.shuffle(nm)
                edges = [(nm[j], nm[rr.randrange(j)]) for j in range(1, 128)]
                edges.append(edges[random.Random((90001 + 977 * s) * 7 + 1)
                                   .randrange(len(edges))])
            else:
                edges = build_cycle_forest(128, 3, seed=90001 + 977 * s)
            holo = graph_holo(128, edges)
            oks.append(run(holo, H, 70001 * s + L, SCALE, 600.0)[1])
        k = sum(oks)
        lo, hi = wilson(k, len(oks))
        print(f"  L={L}: {k}/{len(oks)}  p={k/len(oks):.2f} [{lo:.2f},{hi:.2f}]",
              flush=True)
        e1[L] = {"solved": k, "n": len(oks), "ci95": [lo, hi]}
    fp = fisher(e1[2]["solved"], e1[2]["n"] - e1[2]["solved"],
                e1[3]["solved"], e1[3]["n"] - e1[3]["solved"])
    print(f"  Fisher L=2 vs L=3: p={fp:.4f}", flush=True)
    e1["fisher_vs_L3"] = fp
    out["E1"] = e1

    # ---------------- E3 ----------------
    print("\n=== E3  tree shape at L=64, n=128, 20 seeds each, T=600 ===", flush=True)
    e3 = {}
    for kind in ("path", "star"):
        oks = []
        for s in range(20):
            edges = build_shape(128, 64, kind, seed=55001 + 977 * s)
            holo = graph_holo(128, edges)
            oks.append(run(holo, H, 81001 * s + (0 if kind == "path" else 1),
                           SCALE, 600.0)[1])
        k = sum(oks)
        lo, hi = wilson(k, len(oks))
        print(f"  {kind:>5}: {k}/{len(oks)}  p={k/len(oks):.2f} [{lo:.2f},{hi:.2f}]",
              flush=True)
        e3[kind] = {"solved": k, "n": len(oks), "ci95": [lo, hi]}
    fp = fisher(e3["path"]["solved"], e3["path"]["n"] - e3["path"]["solved"],
                e3["star"]["solved"], e3["star"]["n"] - e3["star"]["solved"])
    print(f"  Fisher path vs star: p={fp:.4f}", flush=True)
    e3["fisher"] = fp
    out["E3"] = e3

    # ---------------- E4 ----------------
    print("\n=== E4  3-body XORSAT, n=128, 10 seeds, T=600 ===", flush=True)
    print("not a controlled construction: density and rigid fraction co-vary",
          flush=True)
    print(f"{'alpha':>6} {'SATdrawn':>9} {'corefrac':>9} {'solved':>8} {'p':>6} {'CI':>16}",
          flush=True)
    e4 = []
    for alpha in (0.6, 0.7, 0.8, 0.85, 0.9):
        oks, cores, drawn = [], [], 0
        for s in range(10):
            holo, truth = xorsat3(128, alpha, seed=33001 + 131 * s)
            drawn += 1
            if not truth["sat"]:
                continue
            oks.append(run(holo, H, 41001 * s + int(alpha * 100), SCALE, 600.0)[1])
            cores.append(truth["core_frac"])
        if not oks:
            print(f"{alpha:>6} {drawn:>9} {'-':>9} {'0 SAT':>8}", flush=True)
            continue
        k = sum(oks)
        lo, hi = wilson(k, len(oks))
        print(f"{alpha:>6} {drawn:>9} {np.mean(cores):>9.2f} {k:>3}/{len(oks):<3} "
              f"{k/len(oks):>6.2f} [{lo:.2f},{hi:.2f}]", flush=True)
        e4.append({"alpha": alpha, "drawn": drawn, "sat": len(oks),
                   "core_frac_mean": float(np.mean(cores)),
                   "solved": k, "p": k / len(oks), "ci95": [lo, hi]})
    out["E4"] = e4

    # ---------------- E2 ----------------
    print("\n=== E2  finer grid plus n=512, T=400 ===", flush=True)
    e2 = []
    grid = {64: (16, 24, 32, 40, 48, 56, 64),
            128: (48, 64, 80, 96, 112, 128),
            256: (128, 160, 192, 224, 256),
            512: (256, 320, 384, 448)}
    seeds_for = {64: 8, 128: 8, 256: 8, 512: 6}
    for n in (64, 128, 256, 512):
        print(f"  --- n={n} ---", flush=True)
        print(f"  {'L':>5} {'L/n':>6} {'solved':>8} {'p':>6} {'95% CI':>16}", flush=True)
        for L in grid[n]:
            oks = []
            for s in range(seeds_for[n]):
                edges = build_cycle_forest(n, L, seed=31337 + 977 * s + L + n)
                holo = graph_holo(n, edges)
                oks.append(run(holo, H, 65537 * s + L + n, SCALE, 400.0)[1])
            k = sum(oks)
            lo, hi = wilson(k, len(oks))
            print(f"  {L:>5} {L/n:>6.3f} {k:>3}/{len(oks):<3} "
                  f"{k/len(oks):>6.2f} [{lo:.2f},{hi:.2f}]", flush=True)
            e2.append({"n": n, "L": L, "frac": L / n, "solved": k,
                       "trials": len(oks), "p": k / len(oks), "ci95": [lo, hi]})
    out["E2"] = e2

    (HERE / "four_experiments_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {HERE / 'four_experiments_results.json'}")


def rng_i(seed, m):
    return random.Random(seed * 7 + 1).randrange(m)


if __name__ == "__main__":
    main()
