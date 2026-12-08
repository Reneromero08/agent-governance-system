#!/usr/bin/env python3
"""Q57 (q57_mera_holography): Multi-scale MERA Feistel subregion min-cut verification.

Fresh deterministic implementation from the Q57 measurement specification (P-004):
  - Exact integer Dinic max-flow / min-cut with explicit residual-partition
    cut-edge verification (max_flow == cut_edges) on every graph instance.
  - Topology A1 (Primary MERA Feistel): binary-tree 1-bit child-to-parent wires
    + top-scale 1-bit ring bridge across adjacent coarse nodes, at N=64
    (R_small=2, R_full=6) and N=128 (R_small=2, R_full=7), reporting offset=0,
    shift-averaged mean, min, and worst-case cyclic shift across all N shifts.
  - Topology A2 (Diagnostic): full-layer horizontal odd-offset disentangler MERA
    Feistel at N=64 and N=128 across all N cyclic shifts.
  - Topology B (C2): standard balanced half-to-half Feistel at R_small=2 on
    N=64 and N=128 across all N cyclic shifts.
  - Required controls:
      1. Wire-shuffled boundary-permutation topology control (20 deterministic
         seeds, exact same graph |V| and |E|).
      2. Cross-scale N=128 verification (R_small=2 and R_full=7).
      3. Bit-level reversible Feistel forward + inverse execution on 50 random
         64-bit states across Primary MERA, Diagnostic MERA, and Standard Feistel.
  - FormalGen custody: seals results/evidence_q57.json via
    certify_mechanism_with_evidence(...) chained to Q25's verified receipt hash,
    and verifies zero-search cross-lab composition into CAT_CAS EH-11.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import struct
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
Q57_DIR = SCRIPT_DIR.parent
V23_ROOT = Q57_DIR.parent
LAB_ROOT = V23_ROOT.parents[2]
FORMALGEN_DIR = LAB_ROOT / "FORMALGEN"
EH11_MECH_PATH = (
    LAB_ROOT
    / "CAT_CAS"
    / "active"
    / "entropy_hardening"
    / "eh11_holographic_rt_geometry.mechanism.json"
)
Q57_MECH_PATH = Q57_DIR / "q57_mera_holography.mechanism.json"
RESULTS_DIR = Q57_DIR / "results"

# Verified upstream v2_3 receipt hash (Q25 q25_sigma/VERDICT.md)
UPSTREAM_Q25_RECEIPT_HASH = (
    "662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13"
)

# Pinned deterministic PRNG seeds (documented in VERDICT.md Provenance)
SEEDS: Dict[str, int] = {
    "shuffle_primary_n64_r2": 20261208,
    "shuffle_primary_n64_r6": 20261209,
    "shuffle_diag_n64_r2": 20261210,
    "shuffle_diag_n64_r6": 20261211,
    "shuffle_primary_n128_r2": 20261212,
    "shuffle_primary_n128_r7": 20261213,
    "reversibility_64bit": 20261214,
}

if str(FORMALGEN_DIR) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_DIR))

from formalgen.composer import assemble_domain_chain_proof  # noqa: E402
from formalgen.loader import mechanism_from_json  # noqa: E402
from formalgen.pipeline import (  # noqa: E402
    FormalGenPipeline,
    NumericalTestSpec,
    certify_mechanism_with_evidence,
)

Edge = Tuple[int, int, int]  # (u, v, integer_capacity)


# --------------------------------------------------------------------------- #
# Exact integer Dinic max-flow / min-cut with explicit cut-edge audit
# --------------------------------------------------------------------------- #
class MaxFlowAuditTracker:
    """Tracks every Dinic max-flow call and verifies max_flow == cut_edges."""

    def __init__(self) -> None:
        self.calls: int = 0
        self.failures: int = 0

    def exact_min_cut(
        self,
        num_vertices: int,
        boundary_map: Dict[int, int],
        edges: Sequence[Edge],
        subset_a: Set[int],
        n_sites: int,
    ) -> int:
        """Compute exact integer s-t max-flow and verify residual cut capacity."""
        source = num_vertices
        sink = num_vertices + 1
        total_nodes = num_vertices + 2
        total_edge_cap = sum(cap for _, _, cap in edges)
        inf_cap = total_edge_cap + 1000

        adj: List[List[List[int]]] = [[] for _ in range(total_nodes)]

        def add_directed(u: int, v: int, cap: int) -> None:
            adj[u].append([v, cap, len(adj[v])])
            adj[v].append([u, 0, len(adj[u]) - 1])

        def add_undirected(u: int, v: int, cap: int) -> None:
            # Undirected capacity c is equivalent to two opposite arcs of cap c
            # with shared residual reversal; using two opposite directed pairs
            # preserves exact integer flow conservation on undirected graphs.
            adj[u].append([v, cap, len(adj[v])])
            adj[v].append([u, cap, len(adj[u]) - 1])

        for u, v, cap in edges:
            add_undirected(u, v, cap)

        for site in range(n_sites):
            node = boundary_map[site]
            if site in subset_a:
                add_directed(source, node, inf_cap)
            else:
                add_directed(node, sink, inf_cap)

        # Dinic's algorithm (exact integer arithmetic)
        max_flow = 0
        while True:
            level = [-1] * total_nodes
            level[source] = 0
            queue: deque[int] = deque([source])
            while queue:
                u = queue.popleft()
                for v, cap, _ in adj[u]:
                    if cap > 0 and level[v] < 0:
                        level[v] = level[u] + 1
                        queue.append(v)
            if level[sink] < 0:
                break

            ptr = [0] * total_nodes

            def dfs(u: int, pushed: int) -> int:
                if u == sink:
                    return pushed
                adj_u = adj[u]
                while ptr[u] < len(adj_u):
                    edge = adj_u[ptr[u]]
                    v, cap, rev = edge
                    if cap > 0 and level[v] == level[u] + 1:
                        tr = dfs(v, pushed if pushed < cap else cap)
                        if tr > 0:
                            edge[1] -= tr
                            adj[v][rev][1] += tr
                            return tr
                    ptr[u] += 1
                return 0

            while True:
                pushed = dfs(source, inf_cap)
                if pushed == 0:
                    break
                max_flow += pushed

        # Explicit residual-graph reachability BFS from source to extract S-T cut
        reachable = [False] * total_nodes
        reachable[source] = True
        rqueue: deque[int] = deque([source])
        while rqueue:
            u = rqueue.popleft()
            for v, cap, _ in adj[u]:
                if cap > 0 and not reachable[v]:
                    reachable[v] = True
                    rqueue.append(v)

        boundary_ok = (
            reachable[source]
            and (not reachable[sink])
            and all(reachable[boundary_map[s]] for s in subset_a)
            and all(not reachable[boundary_map[s]] for s in range(n_sites) if s not in subset_a)
        )

        cut_edges_cap = 0
        for u, v, cap in edges:
            if reachable[u] != reachable[v]:
                cut_edges_cap += cap

        self.calls += 1
        if (not boundary_ok) or (max_flow != cut_edges_cap):
            self.failures += 1
            raise AssertionError(
                f"Min-cut audit failed: max_flow={max_flow}, cut_edges={cut_edges_cap}, "
                f"boundary_ok={boundary_ok}"
            )
        return max_flow


# --------------------------------------------------------------------------- #
# Circuit-graph constructors (all unit-capacity 1-bit wires)
# --------------------------------------------------------------------------- #
def build_mera_primary_graph(
    n_sites: int, d_rounds: int
) -> Tuple[int, Dict[int, int], List[Edge]]:
    """Pinned Primary MERA Feistel graph: binary-tree isometries + top-scale ring bridge."""
    if n_sites <= 0 or (n_sites & (n_sites - 1)) != 0:
        raise ValueError(f"n_sites must be a power of 2, got {n_sites}")
    if not (1 <= d_rounds <= int(math.log2(n_sites))):
        raise ValueError(f"d_rounds={d_rounds} out of range for N={n_sites}")

    node_id: Dict[Tuple[int, int], int] = {}
    count = 0
    for s in range(d_rounds + 1):
        m_s = n_sites >> s
        for i in range(m_s):
            node_id[(s, i)] = count
            count += 1

    edges: List[Edge] = []
    for s in range(d_rounds):
        m_next = n_sites >> (s + 1)
        for k in range(m_next):
            edges.append((node_id[(s, 2 * k)], node_id[(s + 1, k)], 1))
            edges.append((node_id[(s, 2 * k + 1)], node_id[(s + 1, k)], 1))

    # Top-scale 1-bit ring bridge across adjacent coarse nodes (k, (k+1) mod M_d)
    m_top = n_sites >> d_rounds
    if m_top >= 3:
        for k in range(m_top):
            edges.append((node_id[(d_rounds, k)], node_id[(d_rounds, (k + 1) % m_top)], 1))
    elif m_top == 2:
        edges.append((node_id[(d_rounds, 0)], node_id[(d_rounds, 1)], 1))

    boundary_map = {i: node_id[(0, i)] for i in range(n_sites)}
    return count, boundary_map, edges


def build_mera_disentangler_graph(
    n_sites: int, d_rounds: int
) -> Tuple[int, Dict[int, int], List[Edge]]:
    """Diagnostic MERA Feistel graph: odd-offset horizontal disentanglers + binary isometries."""
    if n_sites <= 0 or (n_sites & (n_sites - 1)) != 0:
        raise ValueError(f"n_sites must be a power of 2, got {n_sites}")
    if not (1 <= d_rounds <= int(math.log2(n_sites))):
        raise ValueError(f"d_rounds={d_rounds} out of range for N={n_sites}")

    node_id: Dict[Tuple[int, int], int] = {}
    count = 0
    for s in range(d_rounds + 1):
        m_s = n_sites >> s
        for i in range(m_s):
            node_id[(s, i)] = count
            count += 1

    edges: List[Edge] = []
    for s in range(d_rounds):
        m_s = n_sites >> s
        # Step 1: odd-offset adjacent 1-bit Feistel disentangler edges
        if m_s >= 4:
            for k in range(m_s // 2):
                u = (2 * k + 1) % m_s
                v = (2 * k + 2) % m_s
                edges.append((node_id[(s, u)], node_id[(s, v)], 1))
        elif m_s == 2:
            edges.append((node_id[(s, 0)], node_id[(s, 1)], 1))
        # Step 2: even-pair binary coarse-graining isometry edges
        for k in range(m_s // 2):
            edges.append((node_id[(s, 2 * k)], node_id[(s + 1, k)], 1))
            edges.append((node_id[(s, 2 * k + 1)], node_id[(s + 1, k)], 1))

    boundary_map = {i: node_id[(0, i)] for i in range(n_sites)}
    return count, boundary_map, edges


def build_standard_feistel_graph(
    n_sites: int, d_rounds: int
) -> Tuple[int, Dict[int, int], List[Edge]]:
    """Topology B: standard balanced half-to-half Feistel with d_rounds unit channels per pair."""
    if n_sites <= 0 or n_sites % 2 != 0:
        raise ValueError(f"n_sites must be positive even, got {n_sites}")
    half = n_sites // 2
    edges: List[Edge] = []
    for _r in range(d_rounds):
        for i in range(half):
            edges.append((i, i + half, 1))
    boundary_map = {i: i for i in range(n_sites)}
    return n_sites, boundary_map, edges


# --------------------------------------------------------------------------- #
# Regression helpers
# --------------------------------------------------------------------------- #
def ols_fit(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    """Exact ordinary least squares fit y = slope * x + intercept with R2."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        raise ValueError("ols_fit requires at least 2 paired points")
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = (sxy / sxx) if sxx > 0.0 else 0.0
    intercept = my - slope * mx
    if syy == 0.0:
        # Constant y series: zero variance explained by either linear or log slope
        r2 = 0.0
    else:
        r2 = (sxy * sxy) / (sxx * syy)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    rmse = math.sqrt(ss_res / n)
    return {
        "r2": round(r2, 10),
        "slope": round(slope, 10),
        "intercept": round(intercept, 10),
        "rmse": round(rmse, 10),
    }


def evaluate_all_shifts_sweep(
    tracker: MaxFlowAuditTracker,
    n_sites: int,
    num_vertices: int,
    boundary_map: Dict[int, int],
    edges: Sequence[Edge],
    lengths: Sequence[int],
) -> Dict[str, Any]:
    """Evaluate exact min-cut for every L across all N cyclic boundary shifts."""
    per_length: List[Dict[str, Any]] = []
    for length in lengths:
        cuts: List[int] = []
        for offset in range(n_sites):
            subset_a = {(offset + j) % n_sites for j in range(length)}
            cuts.append(
                tracker.exact_min_cut(num_vertices, boundary_map, edges, subset_a, n_sites)
            )
        per_length.append(
            {
                "L": length,
                "offset_0": cuts[0],
                "min_shift": min(cuts),
                "mean_shift": round(sum(cuts) / n_sites, 10),
                "max_shift": max(cuts),
                "ratio_offset_0": round(cuts[0] / length, 10),
                "ratio_mean_shift": round((sum(cuts) / n_sites) / length, 10),
                "ratio_max_shift": round(max(cuts) / length, 10),
            }
        )

    xs_lin = [float(row["L"]) for row in per_length]
    xs_log = [math.log2(float(row["L"])) for row in per_length]
    fits: Dict[str, Any] = {}
    for key in ("offset_0", "mean_shift", "max_shift"):
        ys = [float(row[key]) for row in per_length]
        lin = ols_fit(xs_lin, ys)
        log = ols_fit(xs_log, ys)
        fits[key] = {
            "linear": lin,
            "logarithmic": log,
            "r2_log_gt_r2_lin": bool(log["r2"] > lin["r2"]),
        }

    return {
        "n_sites": n_sites,
        "num_vertices": num_vertices,
        "num_edges": len(edges),
        "lengths": list(lengths),
        "per_length": per_length,
        "fits": fits,
    }


def evaluate_wire_shuffled_control(
    tracker: MaxFlowAuditTracker,
    n_sites: int,
    num_vertices: int,
    boundary_map: Dict[int, int],
    edges: Sequence[Edge],
    subregion_l: int,
    n_seeds: int,
    prng_seed: int,
) -> Dict[str, Any]:
    """Exact same graph (|V|, |E| unchanged), uniformly random boundary site permutations."""
    rng = random.Random(prng_seed)
    cuts: List[int] = []
    for _ in range(n_seeds):
        perm = list(range(n_sites))
        rng.shuffle(perm)
        subset_a = set(perm[:subregion_l])
        cuts.append(
            tracker.exact_min_cut(num_vertices, boundary_map, edges, subset_a, n_sites)
        )
    mean_cut = statistics.fmean(cuts)
    std_cut = statistics.stdev(cuts) if len(cuts) > 1 else 0.0
    return {
        "n_sites": n_sites,
        "L": subregion_l,
        "n_seeds": n_seeds,
        "prng_seed": prng_seed,
        "num_vertices": num_vertices,
        "num_edges": len(edges),
        "cuts": cuts,
        "mean": round(mean_cut, 10),
        "std": round(std_cut, 10),
        "min": min(cuts),
        "max": max(cuts),
    }


# --------------------------------------------------------------------------- #
# Bit-level reversible Feistel execution (Primary MERA, Diag MERA, Standard)
# --------------------------------------------------------------------------- #
def _sha256_round_bit(key_bytes: bytes, tag: str, scale: int, idx: int, bit_val: int) -> int:
    msg = key_bytes + tag.encode("ascii") + struct.pack(">IIB", scale, idx, bit_val & 1)
    return hashlib.sha256(msg).digest()[0] & 1


def _sha256_round_u32(key_bytes: bytes, round_idx: int, half_val: int) -> int:
    msg = key_bytes + b"STD_FEISTEL" + struct.pack(">II", round_idx, half_val & 0xFFFFFFFF)
    return struct.unpack(">I", hashlib.sha256(msg).digest()[:4])[0]


def standard_feistel_forward(state_u64: int, d_rounds: int, key_bytes: bytes) -> int:
    left = (state_u64 >> 32) & 0xFFFFFFFF
    right = state_u64 & 0xFFFFFFFF
    for r in range(d_rounds):
        f_val = _sha256_round_u32(key_bytes, r, right)
        left, right = right, left ^ f_val
    return (left << 32) | right


def standard_feistel_inverse(state_u64: int, d_rounds: int, key_bytes: bytes) -> int:
    left = (state_u64 >> 32) & 0xFFFFFFFF
    right = state_u64 & 0xFFFFFFFF
    for r in range(d_rounds - 1, -1, -1):
        f_val = _sha256_round_u32(key_bytes, r, left)
        left, right = right ^ f_val, left
    return (left << 32) | right


def mera_feistel_forward(
    bits: Sequence[int],
    d_rounds: int,
    key_bytes: bytes,
    *,
    use_disentanglers: bool,
    use_top_ring: bool,
) -> List[int]:
    """Reversible bit-level multi-scale binary-tree MERA Feistel forward map."""
    n = len(bits)
    state = [b & 1 for b in bits]
    for s in range(d_rounds):
        step = 1 << s
        m_s = n >> s
        # Optional Step 1: local odd-offset 2-site Feistel disentanglers
        if use_disentanglers:
            if m_s >= 4:
                for k in range(m_s // 2):
                    u = ((2 * k + 1) % m_s) * step
                    v = ((2 * k + 2) % m_s) * step
                    state[v] ^= _sha256_round_bit(key_bytes, "DIS1", s, k, state[u])
                    state[u] ^= _sha256_round_bit(key_bytes, "DIS2", s, k, state[v])
            elif m_s == 2:
                u, v = 0, step
                state[v] ^= _sha256_round_bit(key_bytes, "DIS1", s, 0, state[u])
                state[u] ^= _sha256_round_bit(key_bytes, "DIS2", s, 0, state[v])
        # Step 2: binary coarse-graining 2-site reversible Feistel isometry
        for k in range(m_s // 2):
            l_idx = (2 * k) * step
            r_idx = (2 * k + 1) * step
            state[r_idx] ^= _sha256_round_bit(key_bytes, "ISO1", s, k, state[l_idx])
            state[l_idx] ^= _sha256_round_bit(key_bytes, "ISO2", s, k, state[r_idx])

    # Optional top-scale 1-bit ring Feistel bridge
    if use_top_ring:
        top_step = 1 << d_rounds
        m_top = n >> d_rounds
        if m_top >= 4:
            for k in range(m_top // 2):
                u = (2 * k) * top_step
                v = (2 * k + 1) * top_step
                state[v] ^= _sha256_round_bit(key_bytes, "TOP_E", d_rounds, k, state[u])
            for k in range(m_top // 2):
                u = (2 * k + 1) * top_step
                v = ((2 * k + 2) % m_top) * top_step
                state[v] ^= _sha256_round_bit(key_bytes, "TOP_O", d_rounds, k, state[u])
        elif m_top == 2:
            u, v = 0, top_step
            state[v] ^= _sha256_round_bit(key_bytes, "TOP2A", d_rounds, 0, state[u])
            state[u] ^= _sha256_round_bit(key_bytes, "TOP2B", d_rounds, 0, state[v])
    return state


def mera_feistel_inverse(
    bits: Sequence[int],
    d_rounds: int,
    key_bytes: bytes,
    *,
    use_disentanglers: bool,
    use_top_ring: bool,
) -> List[int]:
    """Exact bit-level inverse of mera_feistel_forward."""
    n = len(bits)
    state = [b & 1 for b in bits]

    if use_top_ring:
        top_step = 1 << d_rounds
        m_top = n >> d_rounds
        if m_top >= 4:
            for k in range(m_top // 2 - 1, -1, -1):
                u = (2 * k + 1) * top_step
                v = ((2 * k + 2) % m_top) * top_step
                state[v] ^= _sha256_round_bit(key_bytes, "TOP_O", d_rounds, k, state[u])
            for k in range(m_top // 2 - 1, -1, -1):
                u = (2 * k) * top_step
                v = (2 * k + 1) * top_step
                state[v] ^= _sha256_round_bit(key_bytes, "TOP_E", d_rounds, k, state[u])
        elif m_top == 2:
            u, v = 0, top_step
            state[u] ^= _sha256_round_bit(key_bytes, "TOP2B", d_rounds, 0, state[v])
            state[v] ^= _sha256_round_bit(key_bytes, "TOP2A", d_rounds, 0, state[u])

    for s in range(d_rounds - 1, -1, -1):
        step = 1 << s
        m_s = n >> s
        for k in range(m_s // 2 - 1, -1, -1):
            l_idx = (2 * k) * step
            r_idx = (2 * k + 1) * step
            state[l_idx] ^= _sha256_round_bit(key_bytes, "ISO2", s, k, state[r_idx])
            state[r_idx] ^= _sha256_round_bit(key_bytes, "ISO1", s, k, state[l_idx])
        if use_disentanglers:
            if m_s >= 4:
                for k in range(m_s // 2 - 1, -1, -1):
                    u = ((2 * k + 1) % m_s) * step
                    v = ((2 * k + 2) % m_s) * step
                    state[u] ^= _sha256_round_bit(key_bytes, "DIS2", s, k, state[v])
                    state[v] ^= _sha256_round_bit(key_bytes, "DIS1", s, k, state[u])
            elif m_s == 2:
                u, v = 0, step
                state[u] ^= _sha256_round_bit(key_bytes, "DIS2", s, 0, state[v])
                state[v] ^= _sha256_round_bit(key_bytes, "DIS1", s, 0, state[u])
    return state


def run_reversibility_controls(prng_seed: int, n_trials: int = 50) -> Dict[str, Any]:
    """Run 50 random 64-bit forward+inverse tests across MERA and standard Feistel."""
    rng = random.Random(prng_seed)
    conditions = [
        ("mera_primary_r2", "mera", 2, False, True),
        ("mera_primary_r6", "mera", 6, False, True),
        ("mera_disentangler_r2", "mera", 2, True, False),
        ("mera_disentangler_r6", "mera", 6, True, False),
        ("standard_feistel_r2", "std", 2, False, False),
        ("standard_feistel_r6", "std", 6, False, False),
    ]
    results: Dict[str, Any] = {}
    total_trials = 0
    total_exact = 0
    total_residual_bits = 0

    for label, kind, d_rounds, use_dis, use_top in conditions:
        exact_ok = 0
        residual_bits = 0
        changed_states = 0
        hamming_fwd: List[int] = []
        for _ in range(n_trials):
            val64 = rng.getrandbits(64)
            key = rng.randbytes(16)
            if kind == "std":
                fwd = standard_feistel_forward(val64, d_rounds, key)
                rec = standard_feistel_inverse(fwd, d_rounds, key)
                res = (val64 ^ rec).bit_count()
                diff = (val64 ^ fwd).bit_count()
            else:
                bits = [(val64 >> b) & 1 for b in range(64)]
                fwd_b = mera_feistel_forward(
                    bits, d_rounds, key, use_disentanglers=use_dis, use_top_ring=use_top
                )
                rec_b = mera_feistel_inverse(
                    fwd_b, d_rounds, key, use_disentanglers=use_dis, use_top_ring=use_top
                )
                res = sum(1 for a, b in zip(bits, rec_b) if a != b)
                diff = sum(1 for a, b in zip(bits, fwd_b) if a != b)
            if res == 0:
                exact_ok += 1
            residual_bits += res
            if diff > 0:
                changed_states += 1
            hamming_fwd.append(diff)

        total_trials += n_trials
        total_exact += exact_ok
        total_residual_bits += residual_bits
        results[label] = {
            "n_trials": n_trials,
            "exact_recovered": exact_ok,
            "residual_bits": residual_bits,
            "changed_forward_states": changed_states,
            "mean_forward_hamming_bits": round(statistics.fmean(hamming_fwd), 4),
        }

    return {
        "prng_seed": prng_seed,
        "n_trials_per_condition": n_trials,
        "total_trials": total_trials,
        "total_exact_recovered": total_exact,
        "total_residual_bits": total_residual_bits,
        "conditions": results,
    }


# --------------------------------------------------------------------------- #
# Main execution
# --------------------------------------------------------------------------- #
def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tracker = MaxFlowAuditTracker()

    lengths_64_rsmall = [4, 8, 12, 16, 24, 32]
    lengths_64_full = [2, 4, 8, 12, 16, 24, 32]
    lengths_128 = [4, 8, 16, 32, 48, 64]

    # 1. Topology A1: Pinned Primary MERA Feistel (binary-tree + top-ring)
    n64_a1_r2_v, n64_a1_r2_b, n64_a1_r2_e = build_mera_primary_graph(64, 2)
    a1_n64_r2_c1 = evaluate_all_shifts_sweep(
        tracker, 64, n64_a1_r2_v, n64_a1_r2_b, n64_a1_r2_e, lengths_64_rsmall
    )
    a1_n64_r2_all7 = evaluate_all_shifts_sweep(
        tracker, 64, n64_a1_r2_v, n64_a1_r2_b, n64_a1_r2_e, lengths_64_full
    )
    a1_n64_r2_ge8_max_slope = ols_fit(
        [8.0, 12.0, 16.0, 24.0, 32.0],
        [float(r["max_shift"]) for r in a1_n64_r2_c1["per_length"] if r["L"] >= 8],
    )["slope"]

    n64_a1_r6_v, n64_a1_r6_b, n64_a1_r6_e = build_mera_primary_graph(64, 6)
    a1_n64_r6 = evaluate_all_shifts_sweep(
        tracker, 64, n64_a1_r6_v, n64_a1_r6_b, n64_a1_r6_e, lengths_64_full
    )

    # Cross-scale N=32 domain-boundary verification (R_small=2 lower bound of [32, 128])
    n32_a1_r2_v, n32_a1_r2_b, n32_a1_r2_e = build_mera_primary_graph(32, 2)
    a1_n32_r2 = evaluate_all_shifts_sweep(
        tracker, 32, n32_a1_r2_v, n32_a1_r2_b, n32_a1_r2_e, [2, 4, 8, 12, 16]
    )

    # Cross-scale N=128 Primary MERA
    n128_a1_r2_v, n128_a1_r2_b, n128_a1_r2_e = build_mera_primary_graph(128, 2)
    a1_n128_r2 = evaluate_all_shifts_sweep(
        tracker, 128, n128_a1_r2_v, n128_a1_r2_b, n128_a1_r2_e, lengths_128
    )
    n128_a1_r7_v, n128_a1_r7_b, n128_a1_r7_e = build_mera_primary_graph(128, 7)
    a1_n128_r7 = evaluate_all_shifts_sweep(
        tracker, 128, n128_a1_r7_v, n128_a1_r7_b, n128_a1_r7_e, lengths_128
    )

    # 2. Topology A2 (Diagnostic): Full-layer Horizontal-Disentangler MERA
    n64_a2_r2_v, n64_a2_r2_b, n64_a2_r2_e = build_mera_disentangler_graph(64, 2)
    a2_n64_r2_c1 = evaluate_all_shifts_sweep(
        tracker, 64, n64_a2_r2_v, n64_a2_r2_b, n64_a2_r2_e, lengths_64_rsmall
    )
    n64_a2_r6_v, n64_a2_r6_b, n64_a2_r6_e = build_mera_disentangler_graph(64, 6)
    a2_n64_r6 = evaluate_all_shifts_sweep(
        tracker, 64, n64_a2_r6_v, n64_a2_r6_b, n64_a2_r6_e, lengths_64_full
    )
    n128_a2_r2_v, n128_a2_r2_b, n128_a2_r2_e = build_mera_disentangler_graph(128, 2)
    a2_n128_r2 = evaluate_all_shifts_sweep(
        tracker, 128, n128_a2_r2_v, n128_a2_r2_b, n128_a2_r2_e, lengths_128
    )
    n128_a2_r7_v, n128_a2_r7_b, n128_a2_r7_e = build_mera_disentangler_graph(128, 7)
    a2_n128_r7 = evaluate_all_shifts_sweep(
        tracker, 128, n128_a2_r7_v, n128_a2_r7_b, n128_a2_r7_e, lengths_128
    )

    # 3. Topology B (C2): Standard balanced half-to-half Feistel
    n64_b_r2_v, n64_b_r2_b, n64_b_r2_e = build_standard_feistel_graph(64, 2)
    b_n64_r2 = evaluate_all_shifts_sweep(
        tracker, 64, n64_b_r2_v, n64_b_r2_b, n64_b_r2_e, lengths_64_full
    )
    n128_b_r2_v, n128_b_r2_b, n128_b_r2_e = build_standard_feistel_graph(128, 2)
    b_n128_r2 = evaluate_all_shifts_sweep(
        tracker, 128, n128_b_r2_v, n128_b_r2_b, n128_b_r2_e, lengths_128
    )

    # 4. Control 1: Wire-shuffled boundary-permutation controls (20 deterministic seeds)
    shuf_a1_n64_r2 = evaluate_wire_shuffled_control(
        tracker, 64, n64_a1_r2_v, n64_a1_r2_b, n64_a1_r2_e, 32, 20, SEEDS["shuffle_primary_n64_r2"]
    )
    shuf_a1_n64_r6 = evaluate_wire_shuffled_control(
        tracker, 64, n64_a1_r6_v, n64_a1_r6_b, n64_a1_r6_e, 32, 20, SEEDS["shuffle_primary_n64_r6"]
    )
    shuf_a2_n64_r2 = evaluate_wire_shuffled_control(
        tracker, 64, n64_a2_r2_v, n64_a2_r2_b, n64_a2_r2_e, 32, 20, SEEDS["shuffle_diag_n64_r2"]
    )
    shuf_a2_n64_r6 = evaluate_wire_shuffled_control(
        tracker, 64, n64_a2_r6_v, n64_a2_r6_b, n64_a2_r6_e, 32, 20, SEEDS["shuffle_diag_n64_r6"]
    )
    shuf_a1_n128_r2 = evaluate_wire_shuffled_control(
        tracker, 128, n128_a1_r2_v, n128_a1_r2_b, n128_a1_r2_e, 64, 20, SEEDS["shuffle_primary_n128_r2"]
    )
    shuf_a1_n128_r7 = evaluate_wire_shuffled_control(
        tracker, 128, n128_a1_r7_v, n128_a1_r7_b, n128_a1_r7_e, 64, 20, SEEDS["shuffle_primary_n128_r7"]
    )

    # Compute exact shuffle-to-MERA enhancement ratios at L = N/2
    def _ratios(shuf_mean: float, sweep_row: Dict[str, Any]) -> Dict[str, float]:
        return {
            "vs_offset_0": round(shuf_mean / float(sweep_row["offset_0"]), 6),
            "vs_mean_shift": round(shuf_mean / float(sweep_row["mean_shift"]), 6),
            "vs_max_shift": round(shuf_mean / float(sweep_row["max_shift"]), 6),
        }

    shuf_a1_n64_r2["ratios"] = _ratios(shuf_a1_n64_r2["mean"], a1_n64_r2_c1["per_length"][-1])
    shuf_a1_n64_r6["ratios"] = _ratios(shuf_a1_n64_r6["mean"], a1_n64_r6["per_length"][-1])
    shuf_a2_n64_r2["ratios"] = _ratios(shuf_a2_n64_r2["mean"], a2_n64_r2_c1["per_length"][-1])
    shuf_a2_n64_r6["ratios"] = _ratios(shuf_a2_n64_r6["mean"], a2_n64_r6["per_length"][-1])
    shuf_a1_n128_r2["ratios"] = _ratios(shuf_a1_n128_r2["mean"], a1_n128_r2["per_length"][-1])
    shuf_a1_n128_r7["ratios"] = _ratios(shuf_a1_n128_r7["mean"], a1_n128_r7["per_length"][-1])

    # 5. Control 3: Bit-level reversible Feistel execution checks
    reversibility = run_reversibility_controls(SEEDS["reversibility_64bit"], n_trials=50)

    # 6. Evaluate preregistered P-004 falsifiers honestly (C1 and C2)
    r2_off0_max = max(r["offset_0"] for r in a1_n64_r2_c1["per_length"])
    r2_shift_max = max(r["max_shift"] for r in a1_n64_r2_c1["per_length"])
    r2_off0_slope = a1_n64_r2_c1["fits"]["offset_0"]["linear"]["slope"]
    r2_n128_max_shift_slope = a1_n128_r2["fits"]["max_shift"]["linear"]["slope"]

    # Universal R_small=2 domain check across N in {32, 64, 128}: 1 <= min_cut <= 4 <= 0.125*N
    r2_domain_min = min(
        min(r["min_shift"] for r in sweep["per_length"])
        for sweep in (a1_n32_r2, a1_n64_r2_all7, a1_n128_r2)
    )
    r2_domain_max = max(
        max(r["max_shift"] for r in sweep["per_length"])
        for sweep in (a1_n32_r2, a1_n64_r2_all7, a1_n128_r2)
    )
    r2_domain_ratio_excess = max(
        max(float(r["max_shift"]) - 0.125 * sweep["n_sites"] for r in sweep["per_length"])
        for sweep in (a1_n32_r2, a1_n64_r2_all7, a1_n128_r2)
    )

    r6_off0_max = max(r["offset_0"] for r in a1_n64_r6["per_length"])
    r6_shift_max = max(r["max_shift"] for r in a1_n64_r6["per_length"])
    r6_row32 = a1_n64_r6["per_length"][-1]
    r6_off0_ratio = r6_row32["ratio_offset_0"]
    r6_mean_ratio = r6_row32["ratio_mean_shift"]
    r6_max_ratio = r6_row32["ratio_max_shift"]
    r6_off0_log_gt_lin = a1_n64_r6["fits"]["offset_0"]["r2_log_gt_r2_lin"]
    r6_mean_log_gt_lin = a1_n64_r6["fits"]["mean_shift"]["r2_log_gt_r2_lin"]
    r6_max_log_gt_lin = a1_n64_r6["fits"]["max_shift"]["r2_log_gt_r2_lin"]

    c1_checks = {
        "rsmall2_off0_max_le_4": bool(r2_off0_max <= 4),
        "rsmall2_worst_shift_max_le_4": bool(r2_shift_max <= 4),
        "rsmall2_off0_slope_le_0_01": bool(r2_off0_slope <= 0.01),
        "rfull6_off0_max_le_12": bool(r6_off0_max <= 12),
        "rfull6_worst_shift_max_le_12": bool(r6_shift_max <= 12),
        "rfull6_off0_ratio32_le_0_25": bool(r6_off0_ratio <= 0.25),
        "rfull6_mean_ratio32_le_0_25": bool(r6_mean_ratio <= 0.25),
        "rfull6_max_ratio32_le_0_25": bool(r6_max_ratio <= 0.25),
        "rfull6_off0_r2_log_gt_lin": bool(r6_off0_log_gt_lin),
        "rfull6_mean_r2_log_gt_lin": bool(r6_mean_log_gt_lin),
        "rfull6_max_r2_log_gt_lin": bool(r6_max_log_gt_lin),
    }
    c1_pass = all(c1_checks.values())

    std_r2 = b_n64_r2["fits"]["offset_0"]["linear"]["r2"]
    std_slope = b_n64_r2["fits"]["offset_0"]["linear"]["slope"]
    std_intercept = b_n64_r2["fits"]["offset_0"]["linear"]["intercept"]
    std_shift_invariant = all(
        r["offset_0"] == r["min_shift"] == r["max_shift"] == 2 * r["L"]
        for r in b_n64_r2["per_length"]
    )
    shuf_min_ratio_primary = min(
        shuf_a1_n64_r2["ratios"]["vs_offset_0"],
        shuf_a1_n64_r2["ratios"]["vs_max_shift"],
        shuf_a1_n64_r6["ratios"]["vs_offset_0"],
        shuf_a1_n64_r6["ratios"]["vs_mean_shift"],
        shuf_a1_n64_r6["ratios"]["vs_max_shift"],
    )

    c2_checks = {
        "std_feistel_r2_ge_0_999": bool(std_r2 >= 0.999),
        "std_feistel_slope_in_1_99_2_01": bool(1.99 <= std_slope <= 2.01),
        "std_feistel_shift_invariant": bool(std_shift_invariant),
        "shuffled_r2_vs_off0_ge_3x": bool(shuf_a1_n64_r2["ratios"]["vs_offset_0"] >= 3.0),
        "shuffled_r2_vs_max_ge_3x": bool(shuf_a1_n64_r2["ratios"]["vs_max_shift"] >= 3.0),
        "shuffled_r6_vs_off0_ge_3x": bool(shuf_a1_n64_r6["ratios"]["vs_offset_0"] >= 3.0),
        "shuffled_r6_vs_max_ge_3x": bool(shuf_a1_n64_r6["ratios"]["vs_max_shift"] >= 3.0),
    }
    c2_pass = all(c2_checks.values())

    overall_status = "VERIFIED" if (c1_pass and c2_pass) else "FALSIFIED"

    # 7. Cross-lab FormalGen zero-search bridge verification: Q57 -> CAT_CAS EH-11
    q57_mech = mechanism_from_json(Q57_MECH_PATH)
    eh11_mech = mechanism_from_json(EH11_MECH_PATH)
    bridge_proof = assemble_domain_chain_proof([q57_mech, eh11_mech])
    bridge_pipe = FormalGenPipeline()
    bridge_pipe.register_mechanism(q57_mech, parent_receipt_hash=UPSTREAM_Q25_RECEIPT_HASH)
    bridge_pipe.register_mechanism(eh11_mech)
    bridge_chain = bridge_pipe.certify_chain(
        ("q57_mera_holography", "cat_cas_eh11_holographic_rt_geometry")
    )
    bridge_witness = dict(bridge_proof.transfer_witnesses[0]) if bridge_proof.transfer_witnesses else {}
    bridge_witness_physical = bool(
        bridge_witness.get("d:rt_mincut_bits", 0.0) >= 1.0
        and bridge_witness.get("d:global_bulk_bits", 0.0) >= 32.0
    )
    cross_lab_bridge = {
        "chain_id": bridge_proof.chain_id,
        "zero_search_assembled": bool(bridge_proof.zero_search_assembled),
        "certified": bool(bridge_chain["certified"]),
        "lean_status": bridge_chain["lean"]["status"],
        "lean_lock_sha256": bridge_chain["lean"]["lock_sha256"],
        "chain_certificate_sha256": bridge_proof.certificate_sha256,
        "morphism_steps": list(bridge_proof.morphism_steps),
        "transfer_witnesses": [dict(w) for w in bridge_proof.transfer_witnesses],
        "transfer_witness_physical": bridge_witness_physical,
        "receipt_errors": list(bridge_chain["receipt_errors"]),
    }

    # 8. Assemble deterministic metrics payload
    metrics: Dict[str, Any] = {
        "question": "Q57",
        "slug": "q57_mera_holography",
        "prediction_id": "P-004",
        "registry_ids": ["DF-FEISTEL-01", "SIGMA-FEISTEL-01"],
        "seeds": SEEDS,
        "maxflow_audit": {
            "algorithm": "dinic_exact_integer_with_residual_cut_verification",
            "total_calls": tracker.calls,
            "verification_failures": tracker.failures,
        },
        "topology_a1_mera_primary": {
            "n32_r_small_2": a1_n32_r2,
            "n64_r_small_2_c1_grid": a1_n64_r2_c1,
            "n64_r_small_2_all7": a1_n64_r2_all7,
            "n64_r_small_2_max_shift_slope_L_ge_8": a1_n64_r2_ge8_max_slope,
            "n64_r_full_6": a1_n64_r6,
            "n128_r_small_2": a1_n128_r2,
            "n128_r_full_7": a1_n128_r7,
            "r_small_2_domain_n32_n64_n128_audit": {
                "min_cut_observed": r2_domain_min,
                "max_cut_observed": r2_domain_max,
                "max_excess_over_0_125_N": round(max(0.0, r2_domain_ratio_excess), 10),
            },
        },
        "topology_a2_mera_disentangler_diagnostic": {
            "n64_r_small_2_c1_grid": a2_n64_r2_c1,
            "n64_r_full_6": a2_n64_r6,
            "n128_r_small_2": a2_n128_r2,
            "n128_r_full_7": a2_n128_r7,
        },
        "topology_b_standard_feistel": {
            "n64_r_small_2": b_n64_r2,
            "n128_r_small_2": b_n128_r2,
        },
        "controls": {
            "wire_shuffled_primary_n64_r2": shuf_a1_n64_r2,
            "wire_shuffled_primary_n64_r6": shuf_a1_n64_r6,
            "wire_shuffled_diag_n64_r2": shuf_a2_n64_r2,
            "wire_shuffled_diag_n64_r6": shuf_a2_n64_r6,
            "wire_shuffled_primary_n128_r2": shuf_a1_n128_r2,
            "wire_shuffled_primary_n128_r7": shuf_a1_n128_r7,
            "bit_reversibility_64bit": reversibility,
        },
        "evaluation": {
            "c1_checks": c1_checks,
            "c1_status": "VERIFIED" if c1_pass else "FALSIFIED",
            "c2_checks": c2_checks,
            "c2_status": "VERIFIED" if c2_pass else "FALSIFIED",
            "overall_status": overall_status,
        },
        "cross_lab_bridge_eh11": cross_lab_bridge,
    }

    metrics_path = RESULTS_DIR / "q57_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # 9. Seal evidence_q57.json via FormalGen certify_mechanism_with_evidence(...)
    numerical_tests = [
        NumericalTestSpec(
            test_id="c1_rsmall2_bound_excess",
            description="Primary MERA R_small=2 excess outside [1, 4] or above 0.125*N across N in {32,64,128} and all shifts",
            evaluator=lambda: float(
                max(
                    0.0,
                    float(1 - r2_domain_min),
                    float(r2_domain_max - 4),
                    float(r2_domain_ratio_excess),
                )
            ),
            predicted=0.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c1_rsmall2_off0_slope",
            description="Primary MERA R_small=2 N=64 offset=0 OLS slope <= 0.01 bits/site",
            evaluator=lambda: float(r2_off0_slope),
            predicted=0.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_rsmall2_n64_max_shift_slope_l_ge_8",
            description="Primary MERA R_small=2 N=64 worst-case shift OLS slope on L in {8,12,16,24,32} <= 0.01 bits/site",
            evaluator=lambda: float(a1_n64_r2_ge8_max_slope),
            predicted=0.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_rsmall2_n128_max_shift_slope",
            description="Primary MERA R_small=2 N=128 worst-case shift all-L OLS slope <= 0.01 bits/site",
            evaluator=lambda: float(r2_n128_max_shift_slope),
            predicted=0.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_rfull6_bound_excess",
            description="Primary MERA R_full=6 N=64 excess above 2*R_full=12 bits across all L and shifts",
            evaluator=lambda: float(max(0, r6_off0_max - 12, r6_shift_max - 12)),
            predicted=0.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c1_rfull6_half_ratio_excess",
            description="Primary MERA R_full=6 N=64 excess of min_cut(32)/32 above 0.25 (off0, mean, max)",
            evaluator=lambda: float(max(0.0, r6_off0_ratio - 0.25, r6_mean_ratio - 0.25, r6_max_ratio - 0.25)),
            predicted=0.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c1_rfull6_log_beats_lin",
            description="Primary MERA R_full=6 N=64 R2_log > R2_lin across offset=0, shift-mean, and shift-max",
            evaluator=lambda: 1.0 if (r6_off0_log_gt_lin and r6_mean_log_gt_lin and r6_max_log_gt_lin) else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c2_std_feistel_r2",
            description="Topology B standard half-to-half Feistel (R_small=2, N=64) OLS R2 >= 0.999",
            evaluator=lambda: float(std_r2),
            predicted=1.0,
            rel_tol=0.001,
        ),
        NumericalTestSpec(
            test_id="c2_std_feistel_slope",
            description="Topology B standard half-to-half Feistel (R_small=2, N=64) OLS slope in [1.99, 2.01]",
            evaluator=lambda: float(std_slope),
            predicted=2.0,
            rel_tol=0.005,
        ),
        NumericalTestSpec(
            test_id="c2_shuffled_ratio_shortfall",
            description="Wire-shuffled primary MERA control shortfall below 3.0x at L=32 (R=2 and R=6)",
            evaluator=lambda: float(max(0.0, 3.0 - shuf_min_ratio_primary)),
            predicted=0.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="control_maxflow_mincut_audit",
            description="Zero residual-partition max_flow != cut_edges discrepancies across all Dinic runs",
            evaluator=lambda: float(tracker.failures),
            predicted=0.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="control_bit_reversibility",
            description="100% bit-identical forward+inverse recovery across 300 random 64-bit Feistel trials",
            evaluator=lambda: float(reversibility["total_exact_recovered"]) / float(reversibility["total_trials"]),
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="cross_lab_eh11_zero_search_bridge",
            description="Zero-search FormalGen + Lean 4.35 certification of q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry with physical witness (rt>=1, N>=32)",
            evaluator=lambda: 1.0
            if (
                cross_lab_bridge["zero_search_assembled"]
                and cross_lab_bridge["certified"]
                and cross_lab_bridge["transfer_witness_physical"]
            )
            else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
    ]

    evidence_payload: Dict[str, Any] = {
        "question": "Q57",
        "slug": "q57_mera_holography",
        "prediction_id": "P-004",
        "registry_ids": ["DF-FEISTEL-01", "SIGMA-FEISTEL-01"],
        "overall_status": overall_status,
        "upstream_q25_receipt_hash": UPSTREAM_Q25_RECEIPT_HASH,
        "metrics_file": "results/q57_metrics.json",
        "metrics_sha256": hashlib.sha256(metrics_path.read_bytes()).hexdigest(),
        "summary": {
            "maxflow_calls": tracker.calls,
            "maxflow_verification_failures": tracker.failures,
            "a1_n64_r2_off0": [r["offset_0"] for r in a1_n64_r2_c1["per_length"]],
            "a1_n64_r2_max_shift": [r["max_shift"] for r in a1_n64_r2_c1["per_length"]],
            "a1_n64_r2_off0_slope": r2_off0_slope,
            "a1_n64_r6_off0": [r["offset_0"] for r in a1_n64_r6["per_length"]],
            "a1_n64_r6_mean_shift": [r["mean_shift"] for r in a1_n64_r6["per_length"]],
            "a1_n64_r6_max_shift": [r["max_shift"] for r in a1_n64_r6["per_length"]],
            "a1_n64_r6_fits": a1_n64_r6["fits"],
            "b_n64_r2_fit": b_n64_r2["fits"]["offset_0"]["linear"],
            "shuffled_a1_n64_r2_mean": shuf_a1_n64_r2["mean"],
            "shuffled_a1_n64_r2_ratios": shuf_a1_n64_r2["ratios"],
            "shuffled_a1_n64_r6_mean": shuf_a1_n64_r6["mean"],
            "shuffled_a1_n64_r6_ratios": shuf_a1_n64_r6["ratios"],
            "reversibility_exact": f"{reversibility['total_exact_recovered']}/{reversibility['total_trials']}",
            "cross_lab_bridge_eh11": cross_lab_bridge,
        },
    }

    sealed = certify_mechanism_with_evidence(
        Q57_MECH_PATH,
        evidence_payload,
        numerical_tests=numerical_tests,
        upstream_receipt_hash=UPSTREAM_Q25_RECEIPT_HASH,
        operation="evidence_q57_mera_holography",
        fail_on_reject=True,
    )

    evidence_path = RESULTS_DIR / "evidence_q57.json"
    evidence_path.write_text(
        json.dumps(sealed, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    fg_cert = sealed["formalgen_certification"]
    ev_receipt = sealed["receipt"]

    # 10. Print structured ASCII summary for verbatim VERDICT.md logging
    print("=== Q57 (q57_mera_holography) MERA Feistel Min-Cut Verification ===")
    print(
        f"Max-flow audit: algorithm=Dinic-exact-int, calls={tracker.calls}, "
        f"cut_verification_failures={tracker.failures}"
    )
    print("")
    print("--- Topology A1: Primary MERA Feistel (binary-tree + top-ring), N=64, R_small=2 ---")
    print(f"Graph: |V|={n64_a1_r2_v}, |E|={len(n64_a1_r2_e)}")
    print("  L   off0  min   mean    max")
    for row in a1_n64_r2_all7["per_length"]:
        print(
            f"  {row['L']:2d}  {row['offset_0']:4d}  {row['min_shift']:3d}  "
            f"{row['mean_shift']:6.3f}  {row['max_shift']:3d}"
        )
    print(
        f"C1 R_small=2 (L in {{4..32}}): off0_max={r2_off0_max}<=4, "
        f"worst_shift_max={r2_shift_max}<=4, off0_slope={r2_off0_slope:.6f}<=0.01, "
        f"max_shift_slope_L>=8={a1_n64_r2_ge8_max_slope:.6f}"
    )
    print("")
    print("--- Topology A1: Primary MERA Feistel (binary-tree + top-ring), N=64, R_full=6 ---")
    print(f"Graph: |V|={n64_a1_r6_v}, |E|={len(n64_a1_r6_e)}")
    print("  L   off0  min   mean    max   ratio_off0  ratio_mean  ratio_max")
    for row in a1_n64_r6["per_length"]:
        print(
            f"  {row['L']:2d}  {row['offset_0']:4d}  {row['min_shift']:3d}  "
            f"{row['mean_shift']:6.3f}  {row['max_shift']:3d}   "
            f"{row['ratio_offset_0']:10.6f}  {row['ratio_mean_shift']:10.6f}  "
            f"{row['ratio_max_shift']:9.6f}"
        )
    for tag in ("offset_0", "mean_shift", "max_shift"):
        fobj = a1_n64_r6["fits"][tag]
        print(
            f"  Fit[{tag:10s}]: R2_log={fobj['logarithmic']['r2']:.6f} "
            f"(slope={fobj['logarithmic']['slope']:.6f}) vs "
            f"R2_lin={fobj['linear']['r2']:.6f} (slope={fobj['linear']['slope']:.6f}) "
            f"-> R2_log>R2_lin={fobj['r2_log_gt_r2_lin']}"
        )
    print(
        f"C1 R_full=6 summary: off0_max={r6_off0_max}<=12, worst_shift_max={r6_shift_max}<=12, "
        f"ratio32_off0={r6_off0_ratio:.6f}<=0.25, ratio32_mean={r6_mean_ratio:.6f}<=0.25, "
        f"ratio32_max={r6_max_ratio:.6f}<=0.25 -> {'VERIFIED' if c1_pass else 'FALSIFIED'}"
    )
    print("")
    print("--- Topology A2 (Diagnostic): Full-Layer Horizontal-Disentangler MERA ---")
    print(
        f"N=64 R_small=2 (|V|={n64_a2_r2_v}, |E|={len(n64_a2_r2_e)}): "
        f"off0={[r['offset_0'] for r in a2_n64_r2_c1['per_length']]}, "
        f"max={[r['max_shift'] for r in a2_n64_r2_c1['per_length']]}, "
        f"slope_all_shifts={a2_n64_r2_c1['fits']['max_shift']['linear']['slope']:.6f}"
    )
    print(
        f"N=64 R_full=6  (|V|={n64_a2_r6_v}, |E|={len(n64_a2_r6_e)}): "
        f"off0={[r['offset_0'] for r in a2_n64_r6['per_length']]}, "
        f"mean={[round(r['mean_shift'], 3) for r in a2_n64_r6['per_length']]}, "
        f"ratio32_off0={a2_n64_r6['per_length'][-1]['ratio_offset_0']:.6f}, "
        f"ratio32_mean={a2_n64_r6['per_length'][-1]['ratio_mean_shift']:.6f}, "
        f"R2_log_off0={a2_n64_r6['fits']['offset_0']['logarithmic']['r2']:.6f}, "
        f"R2_lin_off0={a2_n64_r6['fits']['offset_0']['linear']['r2']:.6f}, "
        f"R2_log_mean={a2_n64_r6['fits']['mean_shift']['logarithmic']['r2']:.6f}"
    )
    print(
        f"N=128 R_full=7 (|V|={n128_a2_r7_v}, |E|={len(n128_a2_r7_e)}): "
        f"off0={[r['offset_0'] for r in a2_n128_r7['per_length']]}, "
        f"ratio64_off0={a2_n128_r7['per_length'][-1]['ratio_offset_0']:.6f}, "
        f"ratio64_mean={a2_n128_r7['per_length'][-1]['ratio_mean_shift']:.6f}, "
        f"R2_log_mean={a2_n128_r7['fits']['mean_shift']['logarithmic']['r2']:.6f}"
    )
    print("")
    print("--- Topology B (C2): Standard Balanced Half-to-Half Feistel, R_small=2 ---")
    print(
        f"N=64  (|V|={n64_b_r2_v}, |E|={len(n64_b_r2_e)}): "
        f"min_cut={[r['offset_0'] for r in b_n64_r2['per_length']]}, "
        f"shift_invariant={std_shift_invariant}, R2={std_r2:.6f}, "
        f"slope={std_slope:.6f}, intercept={std_intercept:.6f}"
    )
    print(
        f"N=128 (|V|={n128_b_r2_v}, |E|={len(n128_b_r2_e)}): "
        f"min_cut={[r['offset_0'] for r in b_n128_r2['per_length']]}, "
        f"R2={b_n128_r2['fits']['offset_0']['linear']['r2']:.6f}, "
        f"slope={b_n128_r2['fits']['offset_0']['linear']['slope']:.6f}"
    )
    print("")
    print("--- Control 1: Wire-Shuffled Topology Control (20 deterministic seeds) ---")
    print(
        f"Primary N=64 R_small=2 L=32 (seed={SEEDS['shuffle_primary_n64_r2']}): "
        f"mean={shuf_a1_n64_r2['mean']:.2f}, std={shuf_a1_n64_r2['std']:.2f}, "
        f"range=[{shuf_a1_n64_r2['min']},{shuf_a1_n64_r2['max']}], "
        f"ratio_vs_off0={shuf_a1_n64_r2['ratios']['vs_offset_0']:.2f}x, "
        f"ratio_vs_mean={shuf_a1_n64_r2['ratios']['vs_mean_shift']:.2f}x, "
        f"ratio_vs_max={shuf_a1_n64_r2['ratios']['vs_max_shift']:.2f}x"
    )
    print(
        f"Primary N=64 R_full=6  L=32 (seed={SEEDS['shuffle_primary_n64_r6']}): "
        f"mean={shuf_a1_n64_r6['mean']:.2f}, std={shuf_a1_n64_r6['std']:.2f}, "
        f"range=[{shuf_a1_n64_r6['min']},{shuf_a1_n64_r6['max']}], "
        f"ratio_vs_off0={shuf_a1_n64_r6['ratios']['vs_offset_0']:.2f}x, "
        f"ratio_vs_mean={shuf_a1_n64_r6['ratios']['vs_mean_shift']:.2f}x, "
        f"ratio_vs_max={shuf_a1_n64_r6['ratios']['vs_max_shift']:.2f}x"
    )
    print(
        f"Diag    N=64 R_small=2 L=32 (seed={SEEDS['shuffle_diag_n64_r2']}): "
        f"mean={shuf_a2_n64_r2['mean']:.2f}, range=[{shuf_a2_n64_r2['min']},{shuf_a2_n64_r2['max']}], "
        f"ratio_vs_off0={shuf_a2_n64_r2['ratios']['vs_offset_0']:.2f}x"
    )
    print(
        f"Diag    N=64 R_full=6  L=32 (seed={SEEDS['shuffle_diag_n64_r6']}): "
        f"mean={shuf_a2_n64_r6['mean']:.2f}, range=[{shuf_a2_n64_r6['min']},{shuf_a2_n64_r6['max']}], "
        f"ratio_vs_off0={shuf_a2_n64_r6['ratios']['vs_offset_0']:.2f}x, "
        f"ratio_vs_mean={shuf_a2_n64_r6['ratios']['vs_mean_shift']:.2f}x"
    )
    print("")
    print("--- Control 2: Cross-Scale N=128 Primary MERA Verification ---")
    print(
        f"Primary N=32  R_small=2 (|V|={n32_a1_r2_v}, |E|={len(n32_a1_r2_e)}): "
        f"L={[r['L'] for r in a1_n32_r2['per_length']]}, "
        f"off0={[r['offset_0'] for r in a1_n32_r2['per_length']]}, "
        f"max={[r['max_shift'] for r in a1_n32_r2['per_length']]}, "
        f"domain_cut_range=[{r2_domain_min},{r2_domain_max}], "
        f"max_excess_over_0.125N={max(0.0, r2_domain_ratio_excess):.6f}"
    )
    print(
        f"Primary N=128 R_small=2 (|V|={n128_a1_r2_v}, |E|={len(n128_a1_r2_e)}): "
        f"off0={[r['offset_0'] for r in a1_n128_r2['per_length']]}, "
        f"max={[r['max_shift'] for r in a1_n128_r2['per_length']]}, "
        f"off0_slope={a1_n128_r2['fits']['offset_0']['linear']['slope']:.6f}, "
        f"max_slope={a1_n128_r2['fits']['max_shift']['linear']['slope']:.6f}, "
        f"shuffled_mean={shuf_a1_n128_r2['mean']:.2f} ({shuf_a1_n128_r2['ratios']['vs_offset_0']:.2f}x)"
    )
    print(
        f"Primary N=128 R_full=7  (|V|={n128_a1_r7_v}, |E|={len(n128_a1_r7_e)}): "
        f"off0={[r['offset_0'] for r in a1_n128_r7['per_length']]}, "
        f"mean={[round(r['mean_shift'], 3) for r in a1_n128_r7['per_length']]}, "
        f"max={[r['max_shift'] for r in a1_n128_r7['per_length']]}, "
        f"ratio64_max={a1_n128_r7['per_length'][-1]['ratio_max_shift']:.6f}, "
        f"R2_log_mean={a1_n128_r7['fits']['mean_shift']['logarithmic']['r2']:.6f} vs "
        f"R2_lin_mean={a1_n128_r7['fits']['mean_shift']['linear']['r2']:.6f}, "
        f"shuffled_mean={shuf_a1_n128_r7['mean']:.2f} ({shuf_a1_n128_r7['ratios']['vs_max_shift']:.2f}x vs max)"
    )
    print("")
    print("--- Control 3: Bit-Level Reversible Feistel Execution (N=64 bits) ---")
    for cond_name, cinfo in reversibility["conditions"].items():
        print(
            f"  {cond_name:22s}: recovered={cinfo['exact_recovered']}/{cinfo['n_trials']}, "
            f"residual_bits={cinfo['residual_bits']}, changed={cinfo['changed_forward_states']}/{cinfo['n_trials']}, "
            f"mean_fwd_hamming={cinfo['mean_forward_hamming_bits']:.2f}"
        )
    print(
        f"Reversibility total: {reversibility['total_exact_recovered']}/{reversibility['total_trials']} "
        f"bit-identical, residual_bits={reversibility['total_residual_bits']}"
    )
    print("")
    print("--- FormalGen Custody & Cross-Lab EH-11 Bridge ---")
    passed_tests = sum(1 for r in fg_cert["numerical_results"] if r["passed"])
    total_tests = len(fg_cert["numerical_results"])
    print(
        f"FormalGen certification: accepted={fg_cert['accepted']}, "
        f"lean_status={fg_cert['lean_status']}, numerical_tests={passed_tests}/{total_tests}"
    )
    print(f"upstream_q25_receipt_hash={UPSTREAM_Q25_RECEIPT_HASH}")
    print(f"formalgen_lean_lock_sha256={fg_cert['lean_lock_sha256']}")
    print(f"formalgen_receipt_sha256={ev_receipt['receipt_hash']}")
    print(
        f"Cross-lab bridge: {cross_lab_bridge['chain_id']} -> "
        f"zero_search={cross_lab_bridge['zero_search_assembled']}, "
        f"certified={cross_lab_bridge['certified']}, "
        f"lean_status={cross_lab_bridge['lean_status']}, "
        f"witness={bridge_witness}, physical={bridge_witness_physical}"
    )
    print(f"Overall earned status: {overall_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
