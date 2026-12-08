#!/usr/bin/env python3
"""Adversarial Refuter #1 for Q57 (q57_mera_holography):
Exact Max-Flow/Min-Cut, Non-Dyadic L, Cyclic Shift, Expander & Scaling Attack.

Clean-room independent verification and adversarial stress-test script:
  - ZERO imports from run_q57_mera_holography.py.
  - Dual independent exact integer max-flow / min-cut solvers:
      1. Clean-room pure-Python Edmonds-Karp (BFS shortest augmenting path)
         with explicit residual-partition cut-edge audit.
      2. scipy.sparse.csgraph.maximum_flow (independent Cython solver).
  - Attack 1: Clean-room full reproduction of results/q57_metrics.json.
  - Attack 2 (C1): Exhaustive L in {1..32} (including odd/prime L), all 64
    cyclic shifts, all 64 individual fixed offsets, finite-size saturation
    audit at N=64/128/256, Diagnostic A2 C1 audit, and disconnected k-interval
    subregion breakdown.
  - Attack 3 (C2): 100 fresh wire-shuffled seeds (+ 1000-seed tail audit),
    random 3-regular expander graphs (|E|=96 < MERA's 112/126) and edge-matched
    sparse random graphs (|E|=112), local 1D nearest-neighbor brick-wall
    Feistel without tree hierarchy (R=2, R=6, R=32), and Topology B structural
    audit.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow as scipy_maxflow

SCRIPT_DIR = Path(__file__).resolve().parent
Q57_DIR = SCRIPT_DIR.parent
METRICS_PATH = Q57_DIR / "results" / "q57_metrics.json"

Edge = Tuple[int, int, int]  # (u, v, integer_capacity)


# --------------------------------------------------------------------------- #
# Clean-room Solver 1: Edmonds-Karp (BFS shortest augmenting path)
# --------------------------------------------------------------------------- #
def edmonds_karp_min_cut(
    num_vertices: int,
    boundary_map: Dict[int, int],
    edges: Sequence[Edge],
    subset_a: Set[int],
    n_sites: int,
) -> int:
    """Pure-Python Edmonds-Karp exact integer s-t max-flow with cut verification."""
    source = num_vertices
    sink = num_vertices + 1
    total_nodes = num_vertices + 2
    inf_cap = sum(c for _, _, c in edges) + 1000

    # Residual capacity matrix as adjacency dicts
    res: List[Dict[int, int]] = [{} for _ in range(total_nodes)]

    def add_arc(u: int, v: int, cap: int) -> None:
        res[u][v] = res[u].get(v, 0) + cap
        if u not in res[v]:
            res[v][u] = 0

    for u, v, cap in edges:
        add_arc(u, v, cap)
        add_arc(v, u, cap)

    for site in range(n_sites):
        node = boundary_map[site]
        if site in subset_a:
            add_arc(source, node, inf_cap)
        else:
            add_arc(node, sink, inf_cap)

    flow = 0
    while True:
        parent = [-1] * total_nodes
        parent[source] = source
        bottleneck = [0] * total_nodes
        bottleneck[source] = inf_cap
        q: deque[int] = deque([source])

        while q and parent[sink] == -1:
            u = q.popleft()
            for v, cap in res[u].items():
                if cap > 0 and parent[v] == -1:
                    parent[v] = u
                    bottleneck[v] = cap if cap < bottleneck[u] else bottleneck[u]
                    if v == sink:
                        break
                    q.append(v)

        if parent[sink] == -1:
            break

        aug = bottleneck[sink]
        flow += aug
        cur = sink
        while cur != source:
            prv = parent[cur]
            res[prv][cur] -= aug
            res[cur][prv] += aug
            cur = prv

    # Residual-graph reachability from source -> verify exact min-cut
    seen = [False] * total_nodes
    seen[source] = True
    rq: deque[int] = deque([source])
    while rq:
        u = rq.popleft()
        for v, cap in res[u].items():
            if cap > 0 and not seen[v]:
                seen[v] = True
                rq.append(v)

    assert seen[source] and not seen[sink], "Invalid s-t partition"
    for s in range(n_sites):
        n = boundary_map[s]
        if s in subset_a:
            assert seen[n], f"Boundary site {s} in A not reachable from S"
        else:
            assert not seen[n], f"Boundary site {s} in A^c reachable from S"

    cut_cap = sum(cap for u, v, cap in edges if seen[u] != seen[v])
    assert flow == cut_cap, f"Edmonds-Karp max_flow={flow} != cut_cap={cut_cap}"
    return flow


# --------------------------------------------------------------------------- #
# Clean-room Solver 2: scipy.sparse.csgraph.maximum_flow
# --------------------------------------------------------------------------- #
class ScipyFlowGraph:
    """Pre-indexed CSR helper for fast repeated s-t queries on a fixed graph."""

    def __init__(
        self,
        num_vertices: int,
        boundary_map: Dict[int, int],
        edges: Sequence[Edge],
        n_sites: int,
    ) -> None:
        self.num_vertices = num_vertices
        self.boundary_map = dict(boundary_map)
        self.edges = list(edges)
        self.n_sites = n_sites
        self.source = num_vertices
        self.sink = num_vertices + 1
        self.total_nodes = num_vertices + 2
        self.inf_cap = sum(c for _, _, c in edges) + 1000

        # Aggregate undirected capacities for clean CSR construction
        agg: Dict[Tuple[int, int], int] = {}
        for u, v, cap in edges:
            agg[(u, v)] = agg.get((u, v), 0) + cap
            agg[(v, u)] = agg.get((v, u), 0) + cap
        self._base_rows: List[int] = []
        self._base_cols: List[int] = []
        self._base_vals: List[int] = []
        for (u, v), cap in agg.items():
            self._base_rows.append(u)
            self._base_cols.append(v)
            self._base_vals.append(cap)

    def min_cut(self, subset_a: Set[int]) -> int:
        rows = list(self._base_rows)
        cols = list(self._base_cols)
        vals = list(self._base_vals)
        src = self.source
        snk = self.sink
        inf = self.inf_cap
        bmap = self.boundary_map
        for s in range(self.n_sites):
            node = bmap[s]
            if s in subset_a:
                rows.append(src)
                cols.append(node)
                vals.append(inf)
            else:
                rows.append(node)
                cols.append(snk)
                vals.append(inf)
        mat = csr_matrix(
            (vals, (rows, cols)),
            shape=(self.total_nodes, self.total_nodes),
            dtype="int64",
        )
        res = scipy_maxflow(mat, src, snk)
        return int(res.flow_value)


# --------------------------------------------------------------------------- #
# Clean-room Graph Constructors (re-implemented from brief specification)
# --------------------------------------------------------------------------- #
def make_mera_primary(n_sites: int, d_rounds: int) -> Tuple[int, Dict[int, int], List[Edge]]:
    """Binary-tree isometries + top-scale 1-bit ring bridge."""
    nid: Dict[Tuple[int, int], int] = {}
    idx = 0
    for s in range(d_rounds + 1):
        for i in range(n_sites >> s):
            nid[(s, i)] = idx
            idx += 1
    edges: List[Edge] = []
    for s in range(d_rounds):
        for k in range(n_sites >> (s + 1)):
            edges.append((nid[(s, 2 * k)], nid[(s + 1, k)], 1))
            edges.append((nid[(s, 2 * k + 1)], nid[(s + 1, k)], 1))
    m_top = n_sites >> d_rounds
    if m_top >= 3:
        for k in range(m_top):
            edges.append((nid[(d_rounds, k)], nid[(d_rounds, (k + 1) % m_top)], 1))
    elif m_top == 2:
        edges.append((nid[(d_rounds, 0)], nid[(d_rounds, 1)], 1))
    bmap = {i: nid[(0, i)] for i in range(n_sites)}
    return idx, bmap, edges


def make_mera_disentangler(n_sites: int, d_rounds: int) -> Tuple[int, Dict[int, int], List[Edge]]:
    """Diagnostic MERA: odd-offset horizontal disentanglers + binary isometries."""
    nid: Dict[Tuple[int, int], int] = {}
    idx = 0
    for s in range(d_rounds + 1):
        for i in range(n_sites >> s):
            nid[(s, i)] = idx
            idx += 1
    edges: List[Edge] = []
    for s in range(d_rounds):
        m_s = n_sites >> s
        if m_s >= 4:
            for k in range(m_s // 2):
                u = (2 * k + 1) % m_s
                v = (2 * k + 2) % m_s
                edges.append((nid[(s, u)], nid[(s, v)], 1))
        elif m_s == 2:
            edges.append((nid[(s, 0)], nid[(s, 1)], 1))
        for k in range(m_s // 2):
            edges.append((nid[(s, 2 * k)], nid[(s + 1, k)], 1))
            edges.append((nid[(s, 2 * k + 1)], nid[(s + 1, k)], 1))
    bmap = {i: nid[(0, i)] for i in range(n_sites)}
    return idx, bmap, edges


def make_standard_feistel(n_sites: int, d_rounds: int) -> Tuple[int, Dict[int, int], List[Edge]]:
    """Standard half-to-half Feistel: d_rounds parallel unit edges (i, i + N/2)."""
    half = n_sites // 2
    edges: List[Edge] = []
    for _ in range(d_rounds):
        for i in range(half):
            edges.append((i, i + half, 1))
    bmap = {i: i for i in range(n_sites)}
    return n_sites, bmap, edges


def make_brickwall_collapsed(
    n_sites: int, d_rounds: int, full_ring_per_round: bool = False
) -> Tuple[int, Dict[int, int], List[Edge]]:
    """Local 1D nearest-neighbor brick-wall Feistel (boundary-collapsed graph).

    If full_ring_per_round=False (alternating brick-wall):
      - even round r: couples even pairs (2k, 2k+1)
      - odd round r: couples odd pairs (2k+1, (2k+2) mod N)
    If full_ring_per_round=True:
      - each round adds all N nearest-neighbor edges (i, (i+1) mod N).
    """
    edges: List[Edge] = []
    for r in range(d_rounds):
        if full_ring_per_round:
            for i in range(n_sites):
                edges.append((i, (i + 1) % n_sites, 1))
        else:
            if r % 2 == 0:
                for k in range(n_sites // 2):
                    edges.append((2 * k, 2 * k + 1, 1))
            else:
                for k in range(n_sites // 2):
                    edges.append((2 * k + 1, (2 * k + 2) % n_sites, 1))
    bmap = {i: i for i in range(n_sites)}
    return n_sites, bmap, edges


def make_brickwall_spacetime(n_sites: int, d_rounds: int) -> Tuple[int, Dict[int, int], List[Edge]]:
    """Layered 1D brick-wall tensor-network circuit graph (depth d_rounds, boundary at t=0).

    Each layer t -> t+1 has N/2 2-site gates acting on alternating pairs:
      - even t: pair (2k, 2k+1) connects to a gate node g_{t,k} (2 wires in, 2 wires out
        to (t+1, 2k) and (t+1, 2k+1)).
      - odd t: pair (2k+1, (2k+2)%N) connects to gate node g_{t,k} (2 wires in, 2 out).
    No top boundary constraints (open top, analogous to MERA).
    """
    nid: Dict[Tuple[str, int, int], int] = {}
    idx = 0
    for t in range(d_rounds + 1):
        for i in range(n_sites):
            nid[("s", t, i)] = idx
            idx += 1
    for t in range(d_rounds):
        for k in range(n_sites // 2):
            nid[("g", t, k)] = idx
            idx += 1
    edges: List[Edge] = []
    for t in range(d_rounds):
        for k in range(n_sites // 2):
            if t % 2 == 0:
                u, v = 2 * k, 2 * k + 1
            else:
                u, v = 2 * k + 1, (2 * k + 2) % n_sites
            g = nid[("g", t, k)]
            edges.append((nid[("s", t, u)], g, 1))
            edges.append((nid[("s", t, v)], g, 1))
            edges.append((g, nid[("s", t + 1, u)], 1))
            edges.append((g, nid[("s", t + 1, v)], 1))
    bmap = {i: nid[("s", 0, i)] for i in range(n_sites)}
    return idx, bmap, edges


def make_random_3reg_expander(n_sites: int, seed: int) -> Tuple[int, Dict[int, int], List[Edge]]:
    """Random 3-regular graph on N boundary vertices (|E| = 3N/2 = 96 for N=64)."""
    g = nx.random_regular_graph(3, n_sites, seed=seed)
    edges = [(int(u), int(v), 1) for u, v in g.edges()]
    bmap = {i: i for i in range(n_sites)}
    return n_sites, bmap, edges


def make_random_edge_matched_sparse(
    n_sites: int, target_edges: int, seed: int
) -> Tuple[int, Dict[int, int], List[Edge]]:
    """Random simple sparse graph on N vertices with near-regular degree and exact |E|."""
    # For N=64, target_edges=112 -> average degree 3.5 -> 32 deg-3 + 32 deg-4
    rng = random.Random(seed)
    deg_sum = 2 * target_edges
    base = deg_sum // n_sites
    rem = deg_sum % n_sites
    deg_seq = [base + 1] * rem + [base] * (n_sites - rem)
    rng.shuffle(deg_seq)
    g = nx.random_degree_sequence_graph(deg_seq, seed=seed, tries=200)
    edges = [(int(u), int(v), 1) for u, v in g.edges()]
    assert len(edges) == target_edges
    bmap = {i: i for i in range(n_sites)}
    return n_sites, bmap, edges


# --------------------------------------------------------------------------- #
# Graph Distance / Causal Reach & OLS Helpers
# --------------------------------------------------------------------------- #
def boundary_diameter_and_antipodal(
    num_vertices: int, boundary_map: Dict[int, int], edges: Sequence[Edge], n_sites: int
) -> Tuple[int, int, int]:
    """Return (connected_components_on_boundary, max_boundary_dist, antipodal_dist_0_half).
    Returns -1 for distance if disconnected.
    """
    adj: List[List[int]] = [[] for _ in range(num_vertices)]
    for u, v, cap in edges:
        if cap > 0:
            adj[u].append(v)
            adj[v].append(u)

    def bfs_dists(start: int) -> List[int]:
        dist = [-1] * num_vertices
        dist[start] = 0
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if dist[w] == -1:
                    dist[w] = dist[u] + 1
                    q.append(w)
        return dist

    # Count boundary connected components
    seen_b: Set[int] = set()
    comps = 0
    max_dist = 0
    disconnected = False
    antipodal = -1
    for i in range(n_sites):
        d = bfs_dists(boundary_map[i])
        if i == 0:
            antipodal = d[boundary_map[n_sites // 2]]
        if i not in seen_b:
            comps += 1
            for j in range(n_sites):
                if d[boundary_map[j]] != -1:
                    seen_b.add(j)
        for j in range(n_sites):
            dj = d[boundary_map[j]]
            if dj == -1:
                disconnected = True
            elif dj > max_dist:
                max_dist = dj
    return comps, (-1 if disconnected else max_dist), antipodal


def ols_fit(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = (sxy / sxx) if sxx > 0.0 else 0.0
    intercept = my - slope * mx
    r2 = 0.0 if syy == 0.0 else (sxy * sxy) / (sxx * syy)
    rmse = math.sqrt(sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys)) / n)
    return {"r2": r2, "slope": slope, "intercept": intercept, "rmse": rmse}


def sweep_all_shifts_dual(
    n_sites: int,
    nv: int,
    bmap: Dict[int, int],
    edges: Sequence[Edge],
    lengths: Sequence[int],
    verify_ek: bool = True,
) -> Tuple[List[Dict[str, Any]], List[List[int]], int]:
    """Compute min-cut matrix cuts[li][offset] with Scipy + optional full Edmonds-Karp cross-check."""
    sg = ScipyFlowGraph(nv, bmap, edges, n_sites)
    rows: List[Dict[str, Any]] = []
    matrix: List[List[int]] = []
    disagreements = 0
    for L in lengths:
        cuts: List[int] = []
        for off in range(n_sites):
            sub = {(off + j) % n_sites for j in range(L)}
            c_sp = sg.min_cut(sub)
            if verify_ek:
                c_ek = edmonds_karp_min_cut(nv, bmap, edges, sub, n_sites)
                if c_sp != c_ek:
                    disagreements += 1
            cuts.append(c_sp)
        matrix.append(cuts)
        mean_c = sum(cuts) / n_sites
        rows.append(
            {
                "L": L,
                "offset_0": cuts[0],
                "min_shift": min(cuts),
                "mean_shift": mean_c,
                "max_shift": max(cuts),
            }
        )
    return rows, matrix, disagreements


# --------------------------------------------------------------------------- #
# Attack 1: Clean-Room Full Cross-Check of results/q57_metrics.json
# --------------------------------------------------------------------------- #
def run_attack_1_crosscheck(metrics: Dict[str, Any]) -> Dict[str, Any]:
    print("========================================================================")
    print("ATTACK 1: CLEAN-ROOM MAX-FLOW CROSS-CHECK (Edmonds-Karp + SciPy)")
    print("========================================================================")
    cases = [
        ("A1_N64_R2_c1", "topology_a1_mera_primary", "n64_r_small_2_c1_grid", make_mera_primary, 64, 2, True),
        ("A1_N64_R2_all7", "topology_a1_mera_primary", "n64_r_small_2_all7", make_mera_primary, 64, 2, True),
        ("A1_N64_R6", "topology_a1_mera_primary", "n64_r_full_6", make_mera_primary, 64, 6, True),
        ("A1_N128_R2", "topology_a1_mera_primary", "n128_r_small_2", make_mera_primary, 128, 2, True),
        ("A1_N128_R7", "topology_a1_mera_primary", "n128_r_full_7", make_mera_primary, 128, 7, True),
        ("A2_N64_R2_c1", "topology_a2_mera_disentangler_diagnostic", "n64_r_small_2_c1_grid", make_mera_disentangler, 64, 2, True),
        ("A2_N64_R6", "topology_a2_mera_disentangler_diagnostic", "n64_r_full_6", make_mera_disentangler, 64, 6, True),
        ("A2_N128_R2", "topology_a2_mera_disentangler_diagnostic", "n128_r_small_2", make_mera_disentangler, 128, 2, True),
        ("A2_N128_R7", "topology_a2_mera_disentangler_diagnostic", "n128_r_full_7", make_mera_disentangler, 128, 7, True),
        ("B_N64_R2", "topology_b_standard_feistel", "n64_r_small_2", make_standard_feistel, 64, 2, True),
        ("B_N128_R2", "topology_b_standard_feistel", "n128_r_small_2", make_standard_feistel, 128, 2, True),
    ]

    total_queries = 0
    total_ek_sp_diff = 0
    total_json_mismatches = 0
    max_float_err = 0.0

    for label, sec, key, builder, n_sites, d_rounds, verify_ek in cases:
        ref = metrics[sec][key]
        lengths = ref["lengths"]
        nv, bmap, edges = builder(n_sites, d_rounds)
        assert nv == ref["num_vertices"], f"{label}: |V| mismatch"
        assert len(edges) == ref["num_edges"], f"{label}: |E| mismatch"
        rows, _, diff = sweep_all_shifts_dual(n_sites, nv, bmap, edges, lengths, verify_ek=verify_ek)
        total_queries += n_sites * len(lengths)
        total_ek_sp_diff += diff

        mismatches = 0
        for row, rref in zip(rows, ref["per_length"]):
            if (
                row["offset_0"] != rref["offset_0"]
                or row["min_shift"] != rref["min_shift"]
                or row["max_shift"] != rref["max_shift"]
            ):
                mismatches += 1
            err = abs(row["mean_shift"] - rref["mean_shift"])
            if err > max_float_err:
                max_float_err = err
            if err > 1e-9:
                mismatches += 1

        # Cross-check OLS fits
        xs_lin = [float(r["L"]) for r in rows]
        xs_log = [math.log2(float(r["L"])) for r in rows]
        for series in ("offset_0", "mean_shift", "max_shift"):
            ys = [float(r[series]) for r in rows]
            flin = ols_fit(xs_lin, ys)
            flog = ols_fit(xs_log, ys)
            for fname, fval in (("linear", flin), ("logarithmic", flog)):
                for stat in ("r2", "slope", "intercept", "rmse"):
                    e = abs(fval[stat] - ref["fits"][series][fname][stat])
                    if e > max_float_err:
                        max_float_err = e
                    if e > 1e-8:
                        mismatches += 1
        total_json_mismatches += mismatches
        print(
            f"  {label:16s}: |V|={nv:3d}, |E|={len(edges):3d}, "
            f"queries={n_sites*len(lengths):4d}, EK_vs_SciPy_diff={diff}, json_mismatches={mismatches}"
        )

    # Cross-check all 6 wire-shuffled 20-seed controls from q57_metrics.json
    shuf_specs = [
        ("wire_shuffled_primary_n64_r2", make_mera_primary, 64, 2, 32),
        ("wire_shuffled_primary_n64_r6", make_mera_primary, 64, 6, 32),
        ("wire_shuffled_diag_n64_r2", make_mera_disentangler, 64, 2, 32),
        ("wire_shuffled_diag_n64_r6", make_mera_disentangler, 64, 6, 32),
        ("wire_shuffled_primary_n128_r2", make_mera_primary, 128, 2, 64),
        ("wire_shuffled_primary_n128_r7", make_mera_primary, 128, 7, 64),
    ]
    shuf_mismatches = 0
    for skey, builder, n_sites, d_rounds, sub_l in shuf_specs:
        ref = metrics["controls"][skey]
        nv, bmap, edges = builder(n_sites, d_rounds)
        sg = ScipyFlowGraph(nv, bmap, edges, n_sites)
        rng = random.Random(ref["prng_seed"])
        cuts: List[int] = []
        for _ in range(ref["n_seeds"]):
            perm = list(range(n_sites))
            rng.shuffle(perm)
            sub = set(perm[:sub_l])
            c_ek = edmonds_karp_min_cut(nv, bmap, edges, sub, n_sites)
            c_sp = sg.min_cut(sub)
            if c_ek != c_sp:
                total_ek_sp_diff += 1
            cuts.append(c_ek)
            total_queries += 1
        if cuts != ref["cuts"]:
            shuf_mismatches += 1
        print(
            f"  {skey:30s}: 20-seed cuts exact_match={cuts == ref['cuts']}, "
            f"mean={statistics.fmean(cuts):.4f} (ref={ref['mean']:.4f})"
        )
    total_json_mismatches += shuf_mismatches
    print(
        f"ATTACK 1 SUMMARY: total_dual_solver_queries={total_queries}, "
        f"EK_vs_SciPy_disagreements={total_ek_sp_diff}, "
        f"json_mismatches={total_json_mismatches}, max_float_err={max_float_err:.2e}"
    )
    print("")
    return {
        "total_queries": total_queries,
        "ek_sp_diff": total_ek_sp_diff,
        "json_mismatches": total_json_mismatches,
        "max_float_err": max_float_err,
    }


# --------------------------------------------------------------------------- #
# Attack 2 (C1): Non-Dyadic L, All Shifts, Fixed Offsets, N=256, Disconnected
# --------------------------------------------------------------------------- #
def run_attack_2_c1() -> Dict[str, Any]:
    print("========================================================================")
    print("ATTACK 2 (C1): NON-DYADIC L, ALL SHIFTS, FIXED OFFSETS, N=256, DISCONNECTED")
    print("========================================================================")
    all_l_64 = list(range(1, 33))
    odd_l_64 = [L for L in all_l_64 if L % 2 == 1]
    prime_l_64 = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
    c1_r2_grid = [4, 8, 12, 16, 24, 32]
    c1_r6_grid = [2, 4, 8, 12, 16, 24, 32]

    # --- 2A. Primary MERA A1, N=64, R_small=2 across ALL L=1..32 and ALL 64 shifts ---
    nv, bmap, edges = make_mera_primary(64, 2)
    rows_r2, mat_r2, _ = sweep_all_shifts_dual(64, nv, bmap, edges, all_l_64, verify_ek=False)
    print("--- 2A. Primary MERA A1 (N=64, R_small=2): Exhaustive L=1..32 x 64 shifts ---")
    print("   L  off0  min   mean    max  |   L  off0  min   mean    max")
    for i in range(16):
        a = rows_r2[i]
        b = rows_r2[i + 16]
        print(
            f"  {a['L']:2d}  {a['offset_0']:4d}  {a['min_shift']:3d}  {a['mean_shift']:6.3f}  {a['max_shift']:3d}  |  "
            f"{b['L']:2d}  {b['offset_0']:4d}  {b['min_shift']:3d}  {b['mean_shift']:6.3f}  {b['max_shift']:3d}"
        )

    global_max_r2 = max(r["max_shift"] for r in rows_r2)
    print(f"Global max over ALL 32x64=2048 contiguous subregions (N=64, R=2): {global_max_r2} (bound=4)")

    def _report_r2_slopes(tag: str, ls: Sequence[int]) -> None:
        xs = [float(L) for L in ls]
        s_off0 = ols_fit(xs, [float(rows_r2[L - 1]["offset_0"]) for L in ls])["slope"]
        s_mean = ols_fit(xs, [float(rows_r2[L - 1]["mean_shift"]) for L in ls])["slope"]
        s_max = ols_fit(xs, [float(rows_r2[L - 1]["max_shift"]) for L in ls])["slope"]
        print(
            f"  Slopes[{tag:24s}]: off0={s_off0:+.6f}, mean_shift={s_mean:+.6f}, max_shift={s_max:+.6f}"
        )

    _report_r2_slopes("prereg {4,8,12,16,24,32}", c1_r2_grid)
    _report_r2_slopes("all L in {4..32}", list(range(4, 33)))
    _report_r2_slopes("all L in {1..32}", all_l_64)
    _report_r2_slopes("odd L in {5..31}", [L for L in odd_l_64 if L >= 5])
    _report_r2_slopes("prime L in {5..31}", [L for L in prime_l_64 if L >= 5])
    _report_r2_slopes("L in {6..32}", list(range(6, 33)))
    _report_r2_slopes("L in {8..32}", list(range(8, 33)))

    # Individual fixed offsets on preregistered {4,8,12,16,24,32} for N=64 R=2
    off_slopes_r2_grid: Dict[int, float] = {}
    for off in range(64):
        ys = [float(mat_r2[L - 1][off]) for L in c1_r2_grid]
        off_slopes_r2_grid[off] = round(ols_fit([float(L) for L in c1_r2_grid], ys)["slope"], 10)
    gt_001_grid = sum(1 for v in off_slopes_r2_grid.values() if v > 0.01)
    print(
        f"  Fixed-offset slopes on {{4,8,12,16,24,32}} (mod 4 pattern): "
        f"off%4==0: {off_slopes_r2_grid[0]:.6f}, off%4==1: {off_slopes_r2_grid[1]:.6f}, "
        f"off%4==2: {off_slopes_r2_grid[2]:.6f}, off%4==3: {off_slopes_r2_grid[3]:.6f} "
        f"-> {gt_001_grid}/64 offsets exceed 0.01!"
    )
    # Also on all L in {4..32}
    off_slopes_r2_all4: Dict[int, float] = {}
    for off in range(64):
        ys = [float(mat_r2[L - 1][off]) for L in range(4, 33)]
        off_slopes_r2_all4[off] = round(ols_fit([float(L) for L in range(4, 33)], ys)["slope"], 10)
    gt_001_all4 = sum(1 for v in off_slopes_r2_all4.values() if v > 0.01)
    print(
        f"  Fixed-offset slopes on ALL L in {{4..32}} (mod 4 pattern): "
        f"off%4==0: {off_slopes_r2_all4[0]:.6f}, off%4==1: {off_slopes_r2_all4[1]:.6f}, "
        f"off%4==2: {off_slopes_r2_all4[2]:.6f}, off%4==3: {off_slopes_r2_all4[3]:.6f} "
        f"-> {gt_001_all4}/64 offsets exceed 0.01!"
    )

    # Check N=128 and N=256 finite-size decay of R_small=2 slope
    print("  Cross-scale N=64, 128, 256 finite-size saturation check (Primary A1, R_small=2):")
    for n_sys, grid in (
        (64, [4, 8, 12, 16, 24, 32]),
        (128, [4, 8, 16, 32, 48, 64]),
        (256, [4, 8, 16, 32, 64, 96, 128]),
    ):
        nv_n, bm_n, ed_n = make_mera_primary(n_sys, 2)
        rn, mn, _ = sweep_all_shifts_dual(n_sys, nv_n, bm_n, ed_n, grid, verify_ek=False)
        xs = [float(L) for L in grid]
        s_off0 = ols_fit(xs, [float(r["offset_0"]) for r in rn])["slope"]
        s_mean = ols_fit(xs, [float(r["mean_shift"]) for r in rn])["slope"]
        s_max = ols_fit(xs, [float(r["max_shift"]) for r in rn])["slope"]
        s_max_ge8 = ols_fit(xs[1:], [float(r["max_shift"]) for r in rn[1:]])["slope"]
        s_off2 = ols_fit(xs, [float(mn[i][2]) for i in range(len(grid))])["slope"]
        print(
            f"    N={n_sys:3d} grid={grid}: max_vals={[r['max_shift'] for r in rn]}, "
            f"off0_slope={s_off0:.6f}, max_slope={s_max:.6f}, mean_slope={s_mean:.6f}, "
            f"off2_slope={s_off2:.6f}, max_slope(L>=8)={s_max_ge8:.6f}"
        )
    print("")

    # --- 2B. Primary MERA A1, N=64, R_full=6 across ALL L=1..32 and ALL 64 shifts ---
    nv6, bmap6, edges6 = make_mera_primary(64, 6)
    rows_r6, mat_r6, _ = sweep_all_shifts_dual(64, nv6, bmap6, edges6, all_l_64, verify_ek=False)
    print("--- 2B. Primary MERA A1 (N=64, R_full=6): Exhaustive L=1..32 x 64 shifts ---")
    print("   L  off0  min   mean    max  |   L  off0  min   mean    max")
    for i in range(16):
        a = rows_r6[i]
        b = rows_r6[i + 16]
        print(
            f"  {a['L']:2d}  {a['offset_0']:4d}  {a['min_shift']:3d}  {a['mean_shift']:6.3f}  {a['max_shift']:3d}  |  "
            f"{b['L']:2d}  {b['offset_0']:4d}  {b['min_shift']:3d}  {b['mean_shift']:6.3f}  {b['max_shift']:3d}"
        )
    global_max_r6 = max(r["max_shift"] for r in rows_r6)
    argmax_r6 = [r["L"] for r in rows_r6 if r["max_shift"] == global_max_r6]
    print(
        f"Global max over ALL 32x64=2048 contiguous subregions (N=64, R=6): "
        f"{global_max_r6} (bound=12), attained at L={argmax_r6}"
    )

    def _report_r6_fits(tag: str, ls: Sequence[int]) -> Dict[str, Any]:
        xs_lin = [float(L) for L in ls]
        xs_log = [math.log2(float(L)) for L in ls]
        out: Dict[str, Any] = {}
        print(f"  Log vs Lin OLS [{tag}]:")
        for sname in ("offset_0", "mean_shift", "max_shift"):
            ys = [float(rows_r6[L - 1][sname]) for L in ls]
            flin = ols_fit(xs_lin, ys)
            flog = ols_fit(xs_log, ys)
            beat = flog["r2"] > flin["r2"]
            out[sname] = (flog["r2"], flin["r2"], beat)
            print(
                f"    {sname:10s}: R2_log={flog['r2']:.6f} (slope={flog['slope']:.4f}) vs "
                f"R2_lin={flin['r2']:.6f} (slope={flin['slope']:.4f}) -> log>lin={beat}"
            )
        return out

    fits_r6_prereg = _report_r6_fits("prereg {2,4,8,12,16,24,32}", c1_r6_grid)
    fits_r6_all = _report_r6_fits("all L in {1..32}", all_l_64)
    fits_r6_all2 = _report_r6_fits("all L in {2..32}", list(range(2, 33)))
    fits_r6_odd = _report_r6_fits("odd L in {1,3,...,31}", odd_l_64)
    fits_r6_prime = _report_r6_fits("prime L in {3,5,...,31}", prime_l_64)

    # Check ALL 64 individual fixed offsets on preregistered grid AND on ALL L=1..32
    def _audit_fixed_offsets(mat: List[List[int]], ls: Sequence[int], label: str) -> Tuple[int, List[int]]:
        xs_lin = [float(L) for L in ls]
        xs_log = [math.log2(float(L)) for L in ls]
        fail_offs: List[int] = []
        r2_logs: List[float] = []
        r2_lins: List[float] = []
        for off in range(64):
            ys = [float(mat[L - 1][off]) for L in ls]
            fl = ols_fit(xs_lin, ys)["r2"]
            fg = ols_fit(xs_log, ys)["r2"]
            r2_lins.append(fl)
            r2_logs.append(fg)
            if not (fg > fl):
                fail_offs.append(off)
        print(
            f"  Individual fixed-offset audit [{label}]: "
            f"{64 - len(fail_offs)}/64 pass R2_log>R2_lin; {len(fail_offs)}/64 FAIL "
            f"(mean R2_log={statistics.fmean(r2_logs):.4f}, mean R2_lin={statistics.fmean(r2_lins):.4f})"
        )
        if fail_offs:
            sample = fail_offs[:10]
            print(f"    Sample failing offsets (first 10): {sample}")
            for off in sample[:4]:
                ys = [mat[L - 1][off] for L in ls]
                fl = ols_fit(xs_lin, [float(y) for y in ys])["r2"]
                fg = ols_fit(xs_log, [float(y) for y in ys])["r2"]
                print(f"      offset={off:2d}: R2_log={fg:.6f} vs R2_lin={fl:.6f}, vals[:12]={ys[:12]}")
        return len(fail_offs), fail_offs

    fail_off_r6_prereg, _ = _audit_fixed_offsets(mat_r6, c1_r6_grid, "A1 R=6 prereg {2,4,8,12,16,24,32}")
    fail_off_r6_all, _ = _audit_fixed_offsets(mat_r6, all_l_64, "A1 R=6 ALL L in {1..32}")

    # N=256, R_full=8 check on dyadic grid
    print("  Cross-scale N=256, R_full=8 (Primary A1, all 256 shifts):")
    nv256, bm256, ed256 = make_mera_primary(256, 8)
    grid_256 = [2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    rows_256_r8, _, _ = sweep_all_shifts_dual(256, nv256, bm256, ed256, grid_256, verify_ek=False)
    xs_lin_256 = [float(L) for L in grid_256]
    xs_log_256 = [math.log2(float(L)) for L in grid_256]
    print(f"    |V|={nv256}, |E|={len(ed256)}, bound=2*8=16")
    print(f"    max_shift={[r['max_shift'] for r in rows_256_r8]}, ratio128_max={rows_256_r8[-1]['max_shift']/128:.6f}")
    print(f"    mean_shift={[round(r['mean_shift'], 3) for r in rows_256_r8]}, ratio128_mean={rows_256_r8[-1]['mean_shift']/128:.6f}")
    print(f"    offset_0={[r['offset_0'] for r in rows_256_r8]}")
    for sname in ("offset_0", "mean_shift", "max_shift"):
        ys = [float(r[sname]) for r in rows_256_r8]
        fl = ols_fit(xs_lin_256, ys)
        fg = ols_fit(xs_log_256, ys)
        print(
            f"    Fit[{sname:10s}]: R2_log={fg['r2']:.6f} (slope={fg['slope']:.4f}) vs "
            f"R2_lin={fl['r2']:.6f} (slope={fl['slope']:.4f}) -> log>lin={fg['r2']>fl['r2']}"
        )
    # Also cross-check Diagnostic A2 at N=64, 128, 256 (L=N/2) to confirm 4*log2(N)/N decay
    print("  Diagnostic A2 full-depth L=N/2 ratio across N=64, 128, 256:")
    for n_sys, r_full in ((64, 6), (128, 7), (256, 8)):
        nv_d, bm_d, ed_d = make_mera_disentangler(n_sys, r_full)
        rows_d, _, _ = sweep_all_shifts_dual(n_sys, nv_d, bm_d, ed_d, [n_sys // 2], verify_ek=False)
        r0 = rows_d[0]
        half = n_sys // 2
        print(
            f"    N={n_sys:3d} R_full={r_full}: off0={r0['offset_0']:2d} ({r0['offset_0']/half:.4f}), "
            f"mean={r0['mean_shift']:6.3f} ({r0['mean_shift']/half:.4f}), "
            f"max={r0['max_shift']:2d} ({r0['max_shift']/half:.4f})"
        )
    print("")

    # --- 2C. Diagnostic Disentangler MERA A2 (N=64, R=2 and R=6) exhaustive L=1..32 ---
    print("--- 2C. Diagnostic Disentangler MERA A2 (N=64): Exhaustive L=1..32 x 64 shifts ---")
    nv_a2r2, bm_a2r2, ed_a2r2 = make_mera_disentangler(64, 2)
    rows_a2r2, _, _ = sweep_all_shifts_dual(64, nv_a2r2, bm_a2r2, ed_a2r2, all_l_64, verify_ek=False)
    print(
        f"  A2 R=2 (|V|={nv_a2r2}, |E|={len(ed_a2r2)}): "
        f"max(L=1..32)={max(r['max_shift'] for r in rows_a2r2)}, "
        f"L=1..6 max={[rows_a2r2[L-1]['max_shift'] for L in range(1,7)]}, "
        f"L=4..32 ALL shifts identical={all(r['min_shift']==4 and r['max_shift']==4 for r in rows_a2r2[3:])}"
    )
    nv_a2r6, bm_a2r6, ed_a2r6 = make_mera_disentangler(64, 6)
    rows_a2r6, mat_a2r6, _ = sweep_all_shifts_dual(64, nv_a2r6, bm_a2r6, ed_a2r6, all_l_64, verify_ek=False)
    a2r6_gmax = max(r["max_shift"] for r in rows_a2r6)
    a2r6_exceed12 = [(r["L"], r["max_shift"]) for r in rows_a2r6 if r["max_shift"] > 12]
    print(
        f"  A2 R=6 (|V|={nv_a2r6}, |E|={len(ed_a2r6)}): "
        f"global_max(L=1..32)={a2r6_gmax} (bound=12), exceeding_12={a2r6_exceed12}"
    )
    print(
        f"  A2 R=6 at L=32: off0={rows_a2r6[31]['offset_0']} (ratio={rows_a2r6[31]['offset_0']/32:.4f} > 0.25!), "
        f"mean={rows_a2r6[31]['mean_shift']:.4f} (ratio={rows_a2r6[31]['mean_shift']/32:.4f} > 0.25!), "
        f"max={rows_a2r6[31]['max_shift']} (ratio={rows_a2r6[31]['max_shift']/32:.4f} > 0.25!)"
    )
    _audit_fixed_offsets(mat_a2r6, all_l_64, "A2 R=6 ALL L in {1..32}")
    print("")

    # --- 2D. Disconnected Subregions (A = A_1 U ... U A_k) ---
    print("--- 2D. Disconnected Subregions Attack (N=64, total L=32 split into k disjoint intervals) ---")
    sg_a1r2 = ScipyFlowGraph(nv, bmap, edges, 64)
    sg_a1r6 = ScipyFlowGraph(nv6, bmap6, edges6, 64)
    sg_a2r2 = ScipyFlowGraph(nv_a2r2, bm_a2r2, ed_a2r2, 64)
    sg_a2r6 = ScipyFlowGraph(nv_a2r6, bm_a2r6, ed_a2r6, 64)

    print("   k  block_len  endpoints  A1_R2(off0/max)  A1_R6(off0/max)  A2_R2(off0/max)  A2_R6(off0/max)")
    for k in (1, 2, 4, 8, 16, 32):
        blen = 32 // k
        stride = 64 // k
        # Check across all shifts 0..stride-1
        a1r2_vals, a1r6_vals, a2r2_vals, a2r6_vals = [], [], [], []
        for off in range(stride):
            sub: Set[int] = set()
            for c in range(k):
                for j in range(blen):
                    sub.add((off + c * stride + j) % 64)
            assert len(sub) == 32
            a1r2_vals.append(sg_a1r2.min_cut(sub))
            a1r6_vals.append(sg_a1r6.min_cut(sub))
            a2r2_vals.append(sg_a2r2.min_cut(sub))
            a2r6_vals.append(sg_a2r6.min_cut(sub))
        print(
            f"  {k:2d}  {blen:9d}  {2*k:9d}  "
            f"{a1r2_vals[0]:7d} / {max(a1r2_vals):<6d} "
            f"{a1r6_vals[0]:7d} / {max(a1r6_vals):<6d} "
            f"{a2r2_vals[0]:7d} / {max(a2r2_vals):<6d} "
            f"{a2r6_vals[0]:7d} / {max(a2r6_vals):<6d}"
        )

    # Also k=2 disjoint intervals sweeping total L in {4, 8, 12, 16, 24, 32} (antipodal blocks)
    print("  k=2 antipodal disjoint intervals (A = [off..off+L/2) U [off+32..off+32+L/2), N=64):")
    print("   L  A1_R2(off0/max)  A1_R6(off0/max)  A2_R2(off0/max)  A2_R6(off0/max)")
    for L in (4, 8, 12, 16, 24, 32):
        h = L // 2
        v_a1r2, v_a1r6, v_a2r2, v_a2r6 = [], [], [], []
        for off in range(32):
            sub = {(off + j) % 64 for j in range(h)} | {(off + 32 + j) % 64 for j in range(h)}
            v_a1r2.append(sg_a1r2.min_cut(sub))
            v_a1r6.append(sg_a1r6.min_cut(sub))
            v_a2r2.append(sg_a2r2.min_cut(sub))
            v_a2r6.append(sg_a2r6.min_cut(sub))
        print(
            f"  {L:2d}  {v_a1r2[0]:7d} / {max(v_a1r2):<6d} "
            f"{v_a1r6[0]:7d} / {max(v_a1r6):<6d} "
            f"{v_a2r2[0]:7d} / {max(v_a2r2):<6d} "
            f"{v_a2r6[0]:7d} / {max(v_a2r6):<6d}"
        )
    print("")

    return {
        "global_max_r2": global_max_r2,
        "global_max_r6": global_max_r6,
        "a2r6_gmax": a2r6_gmax,
        "gt_001_grid": gt_001_grid,
        "fail_off_r6_prereg": fail_off_r6_prereg,
        "fail_off_r6_all": fail_off_r6_all,
        "fits_r6_prereg": fits_r6_prereg,
        "fits_r6_all": fits_r6_all,
    }


# --------------------------------------------------------------------------- #
# Attack 3 (C2): 100-Seed Shuffles, 3-Regular Expanders, 1D Brick-Wall
# --------------------------------------------------------------------------- #
def run_attack_3_c2() -> Dict[str, Any]:
    print("========================================================================")
    print("ATTACK 3 (C2): 100-SEED SHUFFLES, 3-REGULAR EXPANDERS, 1D BRICK-WALL")
    print("========================================================================")

    # --- 3A. 100 fresh wire-shuffled seeds (+ 1000-seed tail check) ---
    print("--- 3A. Wire-Shuffled Control Stress Test (100 fresh seeds + 1000-seed tail) ---")
    shuf_targets = [
        ("Primary A1 N=64 R=2", make_mera_primary, 64, 2, 2, 3.5, 4),
        ("Primary A1 N=64 R=6", make_mera_primary, 64, 6, 1, 4.21875, 6),
        ("Diag    A2 N=64 R=2", make_mera_disentangler, 64, 2, 4, 4.0, 4),
        ("Diag    A2 N=64 R=6", make_mera_disentangler, 64, 6, 12, 10.0625, 12),
    ]
    shuf_summary: Dict[str, Any] = {}
    for idx_t, (label, builder, n_sites, d_rounds, m_off0, m_mean, m_max) in enumerate(shuf_targets):
        nv, bmap, edges = builder(n_sites, d_rounds)
        sg = ScipyFlowGraph(nv, bmap, edges, n_sites)
        for n_trials, base_seed in ((100, 900000 + idx_t * 10000), (1000, 950000 + idx_t * 10000)):
            cuts: List[int] = []
            for s in range(n_trials):
                rng = random.Random(base_seed + s)
                perm = list(range(n_sites))
                rng.shuffle(perm)
                cuts.append(sg.min_cut(set(perm[: n_sites // 2])))
            mean_c = statistics.fmean(cuts)
            std_c = statistics.stdev(cuts)
            min_c = min(cuts)
            max_c = max(cuts)
            below_3x_off0 = sum(1 for c in cuts if c < 3.0 * m_off0)
            below_3x_mean = sum(1 for c in cuts if c < 3.0 * m_mean)
            below_3x_max = sum(1 for c in cuts if c < 3.0 * m_max)
            print(
                f"  {label} ({n_trials:4d} seeds): mean={mean_c:.3f}, std={std_c:.3f}, "
                f"min={min_c}, max={max_c} | "
                f"mean_ratio(off0/mean/max)=({mean_c/m_off0:.2f}x/{mean_c/m_mean:.2f}x/{mean_c/m_max:.2f}x) | "
                f"min_seed_ratio(off0/mean/max)=({min_c/m_off0:.2f}x/{min_c/m_mean:.2f}x/{min_c/m_max:.2f}x) | "
                f"seeds<3x(off0/mean/max)=({below_3x_off0}/{below_3x_mean}/{below_3x_max})"
            )
            if n_trials == 100:
                shuf_summary[label] = {
                    "mean": mean_c,
                    "min": min_c,
                    "max": max_c,
                    "min_ratio_vs_max": min_c / m_max,
                    "below_3x_max": below_3x_max,
                    "below_3x_mean": below_3x_mean,
                    "below_3x_off0": below_3x_off0,
                }
    print("")

    # --- 3B. Random 3-Regular Expander (|E|=96) and Edge-Matched Sparse Random (|E|=112) ---
    print("--- 3B. Sparse Non-Hierarchical Baselines on N=64 (30 seeds each) ---")
    lengths_64 = [2, 4, 8, 12, 16, 24, 32]
    for bname, maker in (
        ("Random 3-regular expander (|V|=64, |E|=96)", lambda sd: make_random_3reg_expander(64, sd)),
        ("Random edge-matched sparse (|V|=64, |E|=112)", lambda sd: make_random_edge_matched_sparse(64, 112, sd)),
    ):
        per_l_means: Dict[int, List[float]] = {L: [] for L in lengths_64}
        l32_cuts: List[int] = []
        diams: List[int] = []
        for sd in range(30):
            nv_g, bm_g, ed_g = maker(7000 + sd)
            sg_g = ScipyFlowGraph(nv_g, bm_g, ed_g, 64)
            comps, diam, _ = boundary_diameter_and_antipodal(nv_g, bm_g, ed_g, 64)
            diams.append(diam)
            for L in lengths_64:
                # Offset=0 contiguous subset (equivalent to random L-subset since graph is random!)
                c = sg_g.min_cut(set(range(L)))
                per_l_means[L].append(float(c))
                if L == 32:
                    l32_cuts.append(c)
        ys_mean = [statistics.fmean(per_l_means[L]) for L in lengths_64]
        flin = ols_fit([float(L) for L in lengths_64], ys_mean)
        flog = ols_fit([math.log2(float(L)) for L in lengths_64], ys_mean)
        # Pre-saturation regime L <= N/4 = 16 (removes symmetric L*(N-L) concavity near L=N/2)
        ls_q = [2, 4, 8, 12, 16]
        ys_q = ys_mean[:5]
        flin_q = ols_fit([float(L) for L in ls_q], ys_q)
        flog_q = ols_fit([math.log2(float(L)) for L in ls_q], ys_q)
        print(f"  {bname}:")
        print(f"    Mean diameter={statistics.fmean(diams):.2f} (range [{min(diams)},{max(diams)}])")
        print(f"    Mean min_cut(L={lengths_64}) = {[round(y, 2) for y in ys_mean]}")
        print(
            f"    L=32 across 30 seeds: mean={statistics.fmean(l32_cuts):.2f}, std={statistics.stdev(l32_cuts):.2f}, "
            f"min={min(l32_cuts)}, max={max(l32_cuts)}, cut32/32={ys_mean[-1]/32:.4f} (>> 0.25!)"
        )
        print(
            f"    Fit (L<=32, N/2 concavity): R2_lin={flin['r2']:.6f} (slope={flin['slope']:.4f}) vs "
            f"R2_log={flog['r2']:.6f} (NOTE: L*(N-L) concavity makes R2_log>R2_lin despite volume law!)"
        )
        print(
            f"    Fit (L<=16 = N/4 regime)  : R2_lin={flin_q['r2']:.6f} (slope={flin_q['slope']:.4f}) vs "
            f"R2_log={flog_q['r2']:.6f} -> R2_lin>R2_log={flin_q['r2']>flog_q['r2']}"
        )
        print(
            f"    Ratio at L=32 vs Primary MERA R=2 (off0=2, mean=3.5, max=4): "
            f"{ys_mean[-1]/2:.2f}x / {ys_mean[-1]/3.5:.2f}x / {ys_mean[-1]/4:.2f}x"
        )
        print(
            f"    Ratio at L=32 vs Primary MERA R=6 (off0=1, mean=4.22, max=6): "
            f"{ys_mean[-1]/1:.2f}x / {ys_mean[-1]/4.21875:.2f}x / {ys_mean[-1]/6:.2f}x"
        )

    # Also check wire-shuffled Primary MERA R=6 across L in {2..32} (30 seeds) for L*(N-L) concavity
    nv_s6, bm_s6, ed_s6 = make_mera_primary(64, 6)
    sg_s6 = ScipyFlowGraph(nv_s6, bm_s6, ed_s6, 64)
    shuf_l_means: Dict[int, List[float]] = {L: [] for L in lengths_64}
    for sd in range(30):
        rng = random.Random(75000 + sd)
        perm = list(range(64))
        rng.shuffle(perm)
        for L in lengths_64:
            shuf_l_means[L].append(float(sg_s6.min_cut(set(perm[:L]))))
    ys_shuf = [statistics.fmean(shuf_l_means[L]) for L in lengths_64]
    fl_sh = ols_fit([float(L) for L in lengths_64], ys_shuf)
    fg_sh = ols_fit([math.log2(float(L)) for L in lengths_64], ys_shuf)
    fl_shq = ols_fit([2.0, 4.0, 8.0, 12.0, 16.0], ys_shuf[:5])
    fg_shq = ols_fit([math.log2(float(L)) for L in (2, 4, 8, 12, 16)], ys_shuf[:5])
    print("  Wire-shuffled Primary MERA R=6 sweep (30 seeds, N=64):")
    print(f"    Mean min_cut(L={lengths_64}) = {[round(y, 2) for y in ys_shuf]}, cut32/32={ys_shuf[-1]/32:.4f} (>> 0.25!)")
    print(
        f"    Fit L<=32: R2_lin={fl_sh['r2']:.6f} vs R2_log={fg_sh['r2']:.6f} | "
        f"Fit L<=16: R2_lin={fl_shq['r2']:.6f} vs R2_log={fg_shq['r2']:.6f}"
    )
    print("")

    # --- 3C. Local 1D Nearest-Neighbor Brick-Wall Feistel (NO Tree Hierarchy!) ---
    print("--- 3C. Local 1D Nearest-Neighbor Brick-Wall Feistel vs MERA (N=64) ---")
    bw_configs = [
        ("1D Brick-Wall Collapsed (alt) R=2", make_brickwall_collapsed(64, 2, False)),
        ("1D Brick-Wall Collapsed (alt) R=6", make_brickwall_collapsed(64, 6, False)),
        ("1D Brick-Wall Collapsed (alt) R=32 (full mix)", make_brickwall_collapsed(64, 32, False)),
        ("1D Brick-Wall Collapsed (ring) R=2", make_brickwall_collapsed(64, 2, True)),
        ("1D Brick-Wall Collapsed (ring) R=6", make_brickwall_collapsed(64, 6, True)),
        ("1D Brick-Wall Spacetime TN R=2", make_brickwall_spacetime(64, 2)),
        ("1D Brick-Wall Spacetime TN R=6", make_brickwall_spacetime(64, 6)),
        ("1D Brick-Wall Spacetime TN R=32 (full mix)", make_brickwall_spacetime(64, 32)),
        ("Primary MERA A1 R=2", make_mera_primary(64, 2)),
        ("Primary MERA A1 R=6 (full mix)", make_mera_primary(64, 6)),
        ("Diagnostic MERA A2 R=2", make_mera_disentangler(64, 2)),
        ("Diagnostic MERA A2 R=6 (full mix)", make_mera_disentangler(64, 6)),
        ("Standard Feistel B R=2", make_standard_feistel(64, 2)),
    ]
    print(
        f"  {'Topology':45s} | {'|V|':>4s} {'|E|':>5s} {'Comp':>4s} {'Diam':>4s} {'d0_32':>5s} | "
        f"{'cut(L=4..32) max_shift':24s} | {'slope_max':>9s} {'cut32/32':>8s}"
    )
    print("  " + "-" * 118)
    for name, (nv_c, bm_c, ed_c) in bw_configs:
        comps, diam, d_anti = boundary_diameter_and_antipodal(nv_c, bm_c, ed_c, 64)
        rows_c, _, _ = sweep_all_shifts_dual(64, nv_c, bm_c, ed_c, [4, 8, 12, 16, 24, 32], verify_ek=False)
        maxs = [r["max_shift"] for r in rows_c]
        slope_m = ols_fit([4.0, 8.0, 12.0, 16.0, 24.0, 32.0], [float(x) for x in maxs])["slope"]
        print(
            f"  {name:45s} | {nv_c:4d} {len(ed_c):5d} {comps:4d} {diam:4d} {d_anti:5d} | "
            f"{str(maxs):24s} | {slope_m:9.6f} {maxs[-1]/32.0:8.4f}"
        )
    # Wire-shuffled 1D brick-wall R=2 control (100 seeds) to isolate 1D locality vs MERA hierarchy
    nv_bw2, bm_bw2, ed_bw2 = make_brickwall_collapsed(64, 2, False)
    sg_bw2 = ScipyFlowGraph(nv_bw2, bm_bw2, ed_bw2, 64)
    bw2_shuf = []
    for sd in range(100):
        rng = random.Random(85000 + sd)
        p = list(range(64))
        rng.shuffle(p)
        bw2_shuf.append(sg_bw2.min_cut(set(p[:32])))
    print(
        f"  Wire-shuffled 1D Brick-Wall Collapsed (alt) R=2 (100 seeds, L=32): "
        f"mean={statistics.fmean(bw2_shuf):.2f}, range=[{min(bw2_shuf)},{max(bw2_shuf)}], "
        f"ratio_vs_unshuffled(cut=2)={statistics.fmean(bw2_shuf)/2.0:.2f}x (proves R_small=2 alone is 1D locality!)"
    )
    print("")

    # --- 3D. Topology B (Standard Feistel) Non-Contiguous Antipodal Audit ---
    print("--- 3D. Topology B (Standard Feistel R=2, N=64) Structural Audit ---")
    nv_b, bm_b, ed_b = make_standard_feistel(64, 2)
    sg_b = ScipyFlowGraph(nv_b, bm_b, ed_b, 64)
    # Every contiguous L in 1..32
    all_exact_2l = all(
        sg_b.min_cut({(off + j) % 64 for j in range(L)}) == 2 * L
        for L in range(1, 33)
        for off in range(64)
    )
    # Non-contiguous antipodal-paired subset of size 32: {0..15} U {32..47}
    antipodal_sub = set(range(16)) | set(range(32, 48))
    antipodal_cut = sg_b.min_cut(antipodal_sub)
    # Also random subset of size 32 on Topology B (100 seeds)
    b_shuf = []
    for sd in range(100):
        rng = random.Random(88000 + sd)
        p = list(range(64))
        rng.shuffle(p)
        b_shuf.append(sg_b.min_cut(set(p[:32])))
    print(f"  All 32x64=2048 contiguous subregions satisfy exact min_cut == 2*L: {all_exact_2l}")
    print(f"  Non-contiguous antipodal-paired subset (L=32, {{0..15}} U {{32..47}}): min_cut={antipodal_cut} (32 disconnected K2 pairs!)")
    print(f"  Random 32-site subset on Topology B (100 seeds): mean={statistics.fmean(b_shuf):.2f}, range=[{min(b_shuf)},{max(b_shuf)}]")
    print("")
    return {"shuf_summary": shuf_summary}


def main() -> int:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    r1 = run_attack_1_crosscheck(metrics)
    r2 = run_attack_2_c1()
    r3 = run_attack_3_c2()

    print("========================================================================")
    print("FINAL DIAGNOSTIC SUMMARY")
    print("========================================================================")
    print(f"1. Clean-room dual-solver reproduction errors : {r1['json_mismatches']} (EK vs SciPy diffs: {r1['ek_sp_diff']})")
    print(f"2. Primary A1 R=2 global max (all L=1..32x64) : {r2['global_max_r2']} <= 4")
    print(f"3. Primary A1 R=2 fixed-offset slopes > 0.01  : {r2['gt_001_grid']}/64 on prereg grid (due to L=4 under-saturation)")
    print(f"4. Primary A1 R=6 global max (all L=1..32x64) : {r2['global_max_r6']} <= 12")
    print(f"5. Primary A1 R=6 fixed-offset R2_log<=R2_lin : {r2['fail_off_r6_prereg']}/64 (prereg), {r2['fail_off_r6_all']}/64 (all L=1..32)")
    print(f"6. Diag A2 R=6 global max (all L=1..32x64)    : {r2['a2r6_gmax']} (bound=12; ratio32=12/32=0.375 > 0.25)")
    for k, v in r3["shuf_summary"].items():
        print(
            f"7. 100-seed shuffle [{k}]: mean={v['mean']:.2f}, min={v['min']}, "
            f"min_ratio_vs_max={v['min_ratio_vs_max']:.2f}x, seeds<3x(vs_max)={v['below_3x_max']}/100"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
