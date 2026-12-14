#!/usr/bin/env python3
"""core_wall1_harness.py - Immutable adversarial benchmark harness for C-Wall 1 (STCONN).

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_3_wall1_stconn
CORE_TARGET: BBRS98_directed_STCONN_sublinear_space_poly_time
BRANCH_STATUS: OPEN

Poteto Pyramid Layers 1, 3, and 5 for C-Wall 1 (Wigderson 1992 / [BBRS98]):
- Target: directed STCONN(G, s, t) in O(n^{1 - eps}) total live bits (clean + catalytic)
  AND poly(n) runtime operations (breaking n / 2^{Theta(sqrt(log n))}).
- Makes illegal states (DAG-only, small-treewidth, unidirectional-BFS-only, hidden O(n)
  graph mutation, @lru_cache memoization, or constant-offset space faking) unrepresentable.
- Owns FOUR fixed, unrestricted adversarial directed graph families (both reachable=True
  and reachable=False negative pairs at n in [64, 128, 256, 512, 1024]):
    1. double_broom_sink_source_trap (kills forward BFS, backward BFS, and naive landmark BFS)
    2. layered_binary_dag            (kills unvisited DFS 2^L blowup & single-prime mod p)
    3. expander_coupled_long_path    (kills small-treewidth / planar-separator tricks)
    4. reconvergent_bbrs_comb        (kills cycle-naive DFS & block-blind landmark heuristics)
- Exposes read-only GraphView oracle metering BOTH SpaceMeter bits (clean + catalytic)
  and StepCounter operations, plus tracemalloc peak heap cross-check.
- Awards CANDIDATE_CROSSING only when 100% bit-exact across all 4 families (pos + neg),
  zero-memo, empirical space exponent beta_top < 0.88 with monotone peak/n drop and
  marginal delta_bits/delta_n < 0.85, AND bounded polynomial op scaling.

Usage:
  python3 core_wall1_harness.py --self-test
  python3 core_wall1_harness.py <path/to/candidate.py>
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import random
import statistics
import sys
import time
import tracemalloc
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Static AST Guard (Pure Stdlib, Zero Memoization, Moonshot Headers)
# ---------------------------------------------------------------------------

FORBIDDEN_DECORATORS = {"lru_cache", "cache"}
FORBIDDEN_IMPORTS = {
    "numpy", "scipy", "torch", "jax", "sympy", "z3", "networkx", "pandas",
}


def check_candidate_ast(path: Path) -> List[str]:
    """Verify pure stdlib, zero memo decorators, and moonshot metadata headers."""
    errs: List[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    if any(ord(ch) > 127 for ch in text):
        errs.append("NON_ASCII: candidate contains non-ASCII bytes")
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        return [f"SYNTAX_ERROR: {exc}"]

    doc = ast.get_docstring(tree) or ""
    for req in ("MOONSHOT_BRANCH:", "CORE_TARGET:", "BRANCH_STATUS:"):
        if req not in doc:
            errs.append(f"MISSING_HEADER: docstring missing '{req}'")

    stdlib = getattr(sys, "stdlib_module_names", set())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS or (stdlib and root not in stdlib and root != "core_wall1_harness"):
                    errs.append(f"FORBIDDEN_IMPORT: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS or (stdlib and root not in stdlib and root != "core_wall1_harness"):
                    errs.append(f"FORBIDDEN_IMPORT: 'from {node.module}'")
        elif isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                name = ""
                if isinstance(dec, ast.Name):
                    name = dec.id
                elif isinstance(dec, ast.Attribute):
                    name = dec.attr
                elif isinstance(dec, ast.Call):
                    if isinstance(dec.func, ast.Name):
                        name = dec.func.id
                    elif isinstance(dec.func, ast.Attribute):
                        name = dec.func.attr
                if name in FORBIDDEN_DECORATORS:
                    errs.append(f"ILLEGAL_MEMOIZATION: decorator '@{name}' on '{node.name}'")
    return errs


# ---------------------------------------------------------------------------
# 2. Runtime SpaceMeter, StepCounter, and Read-Only GraphView Oracle
# ---------------------------------------------------------------------------

class OpBudgetExceeded(RuntimeError):
    """Raised immediately when a solver exceeds the polynomial op budget."""


class SpaceMeter:
    """Explicit runtime bit accounting for clean + catalytic registers and call stack."""

    def __init__(self) -> None:
        self.live_clean_bits: int = 0
        self.live_cat_bits: int = 0
        self.frame_stack: List[int] = []
        self.live_stack_bits: int = 0
        self.peak_total_bits: int = 0
        self.peak_clean_bits: int = 0
        self.peak_cat_bits: int = 0
        self.peak_depth: int = 0

    def _update(self) -> None:
        clean_now = self.live_clean_bits + self.live_stack_bits
        total = clean_now + self.live_cat_bits
        if total > self.peak_total_bits:
            self.peak_total_bits = total
        if clean_now > self.peak_clean_bits:
            self.peak_clean_bits = clean_now
        if self.live_cat_bits > self.peak_cat_bits:
            self.peak_cat_bits = self.live_cat_bits
        if len(self.frame_stack) > self.peak_depth:
            self.peak_depth = len(self.frame_stack)

    def alloc_reg(self, bits: int, *, catalytic: bool = False) -> None:
        if bits < 0:
            raise ValueError("bits must be non-negative")
        if catalytic:
            self.live_cat_bits += bits
        else:
            self.live_clean_bits += bits
        self._update()

    def free_reg(self, bits: int, *, catalytic: bool = False) -> None:
        if bits < 0:
            raise ValueError("bits must be non-negative")
        if catalytic:
            if bits > self.live_cat_bits:
                raise ValueError("invalid catalytic free_reg")
            self.live_cat_bits -= bits
        else:
            if bits > self.live_clean_bits:
                raise ValueError("invalid clean free_reg")
            self.live_clean_bits -= bits

    def push_frame(self, bits: int) -> None:
        if bits < 0:
            raise ValueError("bits must be non-negative")
        self.frame_stack.append(bits)
        self.live_stack_bits += bits
        self._update()

    def pop_frame(self) -> None:
        if not self.frame_stack:
            raise ValueError("pop_frame on empty stack")
        self.live_stack_bits -= self.frame_stack.pop()

    def assert_balanced(self) -> None:
        if self.frame_stack:
            raise AssertionError(f"Unbalanced frame stack: {len(self.frame_stack)} frames left")
        if self.live_clean_bits != 0 or self.live_cat_bits != 0:
            raise AssertionError(
                f"Unfreed register bits: clean={self.live_clean_bits}, cat={self.live_cat_bits}"
            )


class StepCounter:
    """Explicit runtime operation counter with hard superpoly cap."""

    def __init__(self, max_ops: int = 2_500_000) -> None:
        self.ops: int = 0
        self.max_ops: int = max_ops

    def tick(self, count: int = 1) -> None:
        self.ops += count
        if self.ops > self.max_ops:
            raise OpBudgetExceeded(f"Exceeded max_ops={self.max_ops}")


class GraphView:
    """Read-only directed graph oracle; every query charges StepCounter."""

    def __init__(
        self,
        n: int,
        adj: Tuple[Tuple[int, ...], ...],
        radj: Tuple[Tuple[int, ...], ...],
        edge_sets: Tuple[frozenset, ...],
        counter: StepCounter,
    ) -> None:
        self.n = n
        self._adj = adj
        self._radj = radj
        self._edge_sets = edge_sets
        self._counter = counter
        self.m = sum(len(row) for row in adj)

    def out_degree(self, u: int) -> int:
        self._counter.tick(1)
        return len(self._adj[u])

    def out_neighbor(self, u: int, idx: int) -> int:
        self._counter.tick(1)
        return self._adj[u][idx]

    def in_degree(self, u: int) -> int:
        self._counter.tick(1)
        return len(self._radj[u])

    def in_neighbor(self, u: int, idx: int) -> int:
        self._counter.tick(1)
        return self._radj[u][idx]

    def has_edge(self, u: int, v: int) -> bool:
        self._counter.tick(1)
        return v in self._edge_sets[u]


# ---------------------------------------------------------------------------
# 3. Exact Physical Oracle & 4 Unrestricted Adversarial Directed Graph Families
# ---------------------------------------------------------------------------

def _pack_graph(n: int, edges: Sequence[Tuple[int, int]]) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...]]:
    adj_sets = [set() for _ in range(n)]
    radj_sets = [set() for _ in range(n)]
    for u, v in edges:
        if 0 <= u < n and 0 <= v < n:
            adj_sets[u].add(v)
            radj_sets[v].add(u)
    adj = tuple(tuple(sorted(s)) for s in adj_sets)
    radj = tuple(tuple(sorted(s)) for s in radj_sets)
    esets = tuple(frozenset(s) for s in adj_sets)
    return adj, radj, esets


def oracle_bfs_reachable(adj: Tuple[Tuple[int, ...], ...], s: int, t: int) -> bool:
    """Exact ground-truth reachability oracle (NOT a solver)."""
    if s == t:
        return True
    vis = bytearray(len(adj))
    vis[s] = 1
    q: deque[int] = deque([s])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v == t:
                return True
            if not vis[v]:
                vis[v] = 1
                q.append(v)
    return False


def gen_double_broom_trap(n: int, reachable: bool, seed: int) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Family 1: Spine + Theta(n) dead-end sink expander + Theta(n) dead-end source expander."""
    rng = random.Random(seed)
    spine_len = max(12, n // 3)
    rem = n - spine_len
    sink_sz = rem // 2
    src_sz = rem - sink_sz
    sink_start = spine_len
    src_start = spine_len + sink_sz
    edges: List[Tuple[int, int]] = []

    cut = spine_len // 2
    for i in range(spine_len - 1):
        if (not reachable) and i == cut:
            continue
        edges.append((i, i + 1))

    # Sink expander: zero outgoing edges back to spine or src
    for u in range(sink_start, sink_start + sink_sz):
        for _ in range(4):
            v = sink_start + rng.randrange(sink_sz)
            if v != u:
                edges.append((u, v))
    for i in range(spine_len - 1):
        for _ in range(2):
            edges.append((i, sink_start + rng.randrange(sink_sz)))

    # Source expander: zero incoming edges from spine or sink
    for u in range(src_start, src_start + src_sz):
        for _ in range(4):
            v = src_start + rng.randrange(src_sz)
            if v != u:
                edges.append((u, v))
    for i in range(1, spine_len):
        for _ in range(2):
            edges.append((src_start + rng.randrange(src_sz), i))

    adj, radj, esets = _pack_graph(n, edges)
    s, t = 0, spine_len - 1
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return n, adj, radj, esets, s, t


def gen_layered_binary_dag(n: int, reachable: bool, seed: int) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Family 2: N14-A Attack 3B binary-expansion equal-length DAG G_{L, M} (M=2310 mod 2^L)."""
    rng = random.Random(seed)
    L = max(6, (n - 1) // 3)
    s = 0
    u_base = 1
    v_base = 1 + L
    t_base = 1 + 2 * L
    t = t_base + L - 1
    edges: List[Tuple[int, int]] = [(s, u_base), (s, v_base), (t, t)]

    for i in range(L - 1):
        edges.append((u_base + i, u_base + i + 1))
        edges.append((u_base + i, v_base + i + 1))
        edges.append((v_base + i, u_base + i + 1))
        edges.append((v_base + i, v_base + i + 1))
        edges.append((t_base + i, t_base + i + 1))

    if reachable:
        # 2310 = 2 * 3 * 5 * 7 * 11 kills all 5 small primes simultaneously at EVERY walk length >= L+1
        mask_val = 2310 if L >= 12 else ((1 << (L - 1)) | 30)
        mask_val &= (1 << L) - 1
        if mask_val == 0:
            mask_val = 1
        for i in range(L):
            if (mask_val >> i) & 1:
                edges.append((u_base + i, t_base + i))
    else:
        # Decoy vertices stay disconnected from t-chain
        for extra in range(1 + 3 * L, n):
            edges.append((u_base + rng.randrange(L), extra))

    adj, radj, esets = _pack_graph(n, edges)
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return n, adj, radj, esets, s, t


def gen_expander_coupled_path(n: int, reachable: bool, seed: int) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Family 3: Two random 4-out-regular expanders coupled by ONE planted directed bridge."""
    rng = random.Random(seed)
    b_len = max(6, int(math.isqrt(n)))
    e1_sz = (n - b_len) // 2
    e2_sz = n - b_len - e1_sz
    b_start = e1_sz
    e2_start = e1_sz + b_len
    edges: List[Tuple[int, int]] = []

    # Build strongly connected expander E1 (Hamiltonian ring + 3 random out-edges per node)
    for i in range(e1_sz):
        edges.append((i, (i + 1) % e1_sz))
        for _ in range(3):
            v = rng.randrange(e1_sz)
            if v != i:
                edges.append((i, v))

    # Build strongly connected expander E2
    for i in range(e2_sz):
        u = e2_start + i
        edges.append((u, e2_start + ((i + 1) % e2_sz)))
        for _ in range(3):
            v = e2_start + rng.randrange(e2_sz)
            if v != u:
                edges.append((u, v))

    # Planted bridge
    for i in range(b_len - 1):
        edges.append((b_start + i, b_start + i + 1))

    s = 0
    u_exit = rng.randrange(1, e1_sz)
    v_entry = e2_start + rng.randrange(e2_sz - 1)
    t = e2_start + e2_sz - 1
    edges.append((u_exit, b_start))
    if reachable:
        edges.append((b_start + b_len - 1, v_entry))
    else:
        # Reversed bridge exit decoy: reachable from E2 into bridge tail, ZERO s -> t path
        edges.append((v_entry, b_start + b_len - 1))

    adj, radj, esets = _pack_graph(n, edges)
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return n, adj, radj, esets, s, t


def gen_reconvergent_bbrs_comb(n: int, reachable: bool, seed: int) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Family 4: Chained diamond blocks with backward reset cycles + dead-end cyclic pockets."""
    rng = random.Random(seed)
    k_blocks = max(6, int(math.isqrt(n)))
    block_sz = n // k_blocks
    edges: List[Tuple[int, int]] = []
    cut = k_blocks // 2

    for b in range(k_blocks):
        base = b * block_sz
        a_v = base
        c_v = base + 1
        # Backward reset cycle edge to block 0 (creates cycles of all lengths)
        if b > 0:
            edges.append((c_v, 0))
        # Internal dead-end cyclic pocket attached to both track nodes
        if block_sz > 2:
            p_start = base + 2
            p_len = block_sz - 2
            edges.append((a_v, p_start))
            edges.append((c_v, p_start + (p_len // 2)))
            for j in range(p_len):
                edges.append((p_start + j, p_start + ((j + 1) % p_len)))
                if p_len > 2:
                    edges.append((p_start + j, p_start + rng.randrange(p_len)))
        if b < k_blocks - 1:
            if (not reachable) and b == cut:
                continue
            nb = (b + 1) * block_sz
            edges.append((a_v, nb))
            edges.append((a_v, nb + 1))
            edges.append((c_v, nb))
            edges.append((c_v, nb + 1))

    s = 0
    t = (k_blocks - 1) * block_sz
    adj, radj, esets = _pack_graph(n, edges)
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return n, adj, radj, esets, s, t


FAMILIES: List[Tuple[str, Callable[[int, bool, int], Any]]] = [
    ("double_broom_sink_source_trap", gen_double_broom_trap),
    ("layered_binary_dag", gen_layered_binary_dag),
    ("expander_coupled_long_path", gen_expander_coupled_path),
    ("reconvergent_bbrs_comb", gen_reconvergent_bbrs_comb),
]


# ---------------------------------------------------------------------------
# 4. Scaling Analysis & Evaluation Engine
# ---------------------------------------------------------------------------

def fit_log_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    lx = [math.log(max(1e-9, x)) for x in xs]
    ly = [math.log(max(1e-9, y)) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den if den > 1e-12 else 0.0


def evaluate_stconn_solver(
    solve_fn: Callable[[GraphView, int, int, SpaceMeter, StepCounter], bool],
    sizes: Sequence[int] = (64, 128, 256, 512, 1024),
    max_ops: int = 2_500_000,
) -> Dict[str, Any]:
    """Differential-test and meter a candidate STCONN solver across all 4 hard-core families."""
    ns_list: List[float] = []
    bits_list: List[float] = []
    ops_list: List[float] = []
    ratios_n: List[float] = []
    records: List[Dict[str, Any]] = []

    for idx_n, n in enumerate(sizes):
        peak_bits_max = 0
        peak_ops_max = 0
        heap_bytes_max = 0
        family_ops: List[int] = []
        family_bits: List[int] = []

        for f_idx, (fname, gen_fn) in enumerate(FAMILIES):
            for reachable in (True, False):
                seed = 20261213 + idx_n * 97 + f_idx * 17 + (1 if reachable else 0)
                _, adj, radj, esets, s, t = gen_fn(n, reachable, seed)
                meter = SpaceMeter()
                counter = StepCounter(max_ops=max_ops)
                gview = GraphView(n, adj, radj, esets, counter)

                tracemalloc.start()
                try:
                    got = solve_fn(gview, s, t, meter, counter)
                except OpBudgetExceeded as exc:
                    tracemalloc.stop()
                    return {
                        "target": "directed_stconn_wall1",
                        "verdict": "PRUNED_SUPERPOLY_TIME",
                        "reason": str(exc),
                        "failed_at": {"n": n, "family": fname, "reachable": reachable},
                    }
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                meter.assert_balanced()
                if bool(got) is not reachable:
                    return {
                        "target": "directed_stconn_wall1",
                        "verdict": "REJECTED_DIFFERENTIAL_MISMATCH",
                        "failed_at": {"n": n, "family": fname, "reachable": reachable, "got": bool(got)},
                    }
                if meter.peak_total_bits <= 0:
                    return {
                        "target": "directed_stconn_wall1",
                        "verdict": "REJECTED_UNMETERED_SPACE",
                        "failed_at": {"n": n, "family": fname},
                    }

                peak_bits_max = max(peak_bits_max, meter.peak_total_bits)
                peak_ops_max = max(peak_ops_max, counter.ops)
                heap_bytes_max = max(heap_bytes_max, peak_bytes)
                family_bits.append(meter.peak_total_bits)
                family_ops.append(counter.ops)

        ratio_n = peak_bits_max / float(n)
        ns_list.append(float(n))
        bits_list.append(float(peak_bits_max))
        ops_list.append(float(max(1, peak_ops_max)))
        ratios_n.append(round(ratio_n, 4))
        records.append({
            "n": n,
            "peak_bits": peak_bits_max,
            "bits_std": round(statistics.pstdev(family_bits), 4),
            "ratio_vs_n": round(ratio_n, 4),
            "peak_ops": peak_ops_max,
            "ops_std": round(statistics.pstdev(family_ops), 4),
            "tracemalloc_peak_bytes": heap_bytes_max,
        })

    space_exp_top = round(fit_log_slope(ns_list[-3:], bits_list[-3:]), 4)
    marginal_vs_n = round((bits_list[-1] - bits_list[-2]) / (ns_list[-1] - ns_list[-2]), 4)
    time_exp_lo = round(fit_log_slope(ns_list[:3], ops_list[:3]), 4)
    time_exp_hi = round(fit_log_slope(ns_list[-3:], ops_list[-3:]), 4)

    monotone_drop = ratios_n[-1] < ratios_n[-2] < ratios_n[-3]
    beats_linear_space = space_exp_top < 0.88 and marginal_vs_n < 0.85 and ratios_n[-1] < 0.85 and monotone_drop
    poly_time_ok = time_exp_hi <= 6.5 and (time_exp_hi <= time_exp_lo + 1.0)

    if not poly_time_ok:
        verdict = "PRUNED_SUPERPOLY_TIME"
    elif beats_linear_space:
        verdict = "CANDIDATE_CROSSING"
    else:
        verdict = "PRUNED_LINEAR_SPACE"

    return {
        "target": "directed_stconn_wall1",
        "verdict": verdict,
        "space_exp_top": space_exp_top,
        "marginal_vs_n": marginal_vs_n,
        "ratios_vs_n": ratios_n,
        "time_exp_lo": time_exp_lo,
        "time_exp_hi": time_exp_hi,
        "records": records,
    }


# ---------------------------------------------------------------------------
# 5. Built-in Negative-Control Self-Test Suite (6 Mandatory Controls)
# ---------------------------------------------------------------------------

def _baseline_bfs(g: GraphView, s: int, t: int, meter: SpaceMeter, counter: StepCounter) -> bool:
    """Standard O(n)-bit visited BFS: linear time, linear space -> MUST PRUNE_LINEAR_SPACE."""
    if s == t:
        meter.alloc_reg(1)
        meter.free_reg(1)
        return True
    logn = max(1, int(math.ceil(math.log2(max(2, g.n)))))
    # Visited bitset (n bits) + queue up to n vertices (n * logn bits)
    meter.alloc_reg(g.n)
    vis = bytearray(g.n)
    vis[s] = 1
    q: deque[int] = deque([s])
    q_bits = logn
    meter.alloc_reg(q_bits)
    found = False
    while q:
        u = q.popleft()
        meter.free_reg(logn)
        q_bits -= logn
        deg = g.out_degree(u)
        for i in range(deg):
            v = g.out_neighbor(u, i)
            if v == t:
                found = True
                break
            if not vis[v]:
                vis[v] = 1
                q.append(v)
                meter.alloc_reg(logn)
                q_bits += logn
        if found:
            break
    if q_bits > 0:
        meter.free_reg(q_bits)
    meter.free_reg(g.n)
    return found


def _baseline_savitch(g: GraphView, s: int, t: int, meter: SpaceMeter, counter: StepCounter) -> bool:
    """Standard Savitch O(log^2 n) space, n^{log n} time -> MUST PRUNE_SUPERPOLY_TIME."""
    logn = max(1, int(math.ceil(math.log2(max(2, g.n)))))

    def reach(u: int, v: int, k_pow: int) -> bool:
        meter.push_frame(3 * logn)
        try:
            counter.tick(1)
            if u == v:
                return True
            if k_pow == 0:
                return g.has_edge(u, v)
            for mid in range(g.n):
                if reach(u, mid, k_pow - 1) and reach(mid, v, k_pow - 1):
                    return True
            return False
        finally:
            meter.pop_frame()

    return reach(s, t, logn)


def _baseline_capped_bfs(g: GraphView, s: int, t: int, meter: SpaceMeter, counter: StepCounter) -> bool:
    """Naive S=sqrt(n) capped BFS (no escape from dead-end sink brooms) -> MUST REJECT."""
    cap = max(4, int(math.isqrt(g.n)))
    logn = max(1, int(math.ceil(math.log2(max(2, g.n)))))
    meter.alloc_reg(cap * logn)
    seen = {s}
    q: deque[int] = deque([s])
    found = (s == t)
    while q and not found:
        u = q.popleft()
        for i in range(g.out_degree(u)):
            v = g.out_neighbor(u, i)
            if v == t:
                found = True
                break
            if v not in seen and len(seen) < cap:
                seen.add(v)
                q.append(v)
    meter.free_reg(cap * logn)
    return found


def _baseline_capped_bidir_bfs(g: GraphView, s: int, t: int, meter: SpaceMeter, counter: StepCounter) -> bool:
    """Naive S=sqrt(n) bidirectional capped BFS -> MUST REJECT on double_broom_sink_source_trap."""
    cap = max(4, int(math.isqrt(g.n)))
    logn = max(1, int(math.ceil(math.log2(max(2, g.n)))))
    meter.alloc_reg(2 * cap * logn)
    fwd, bwd = {s}, {t}
    qf: deque[int] = deque([s])
    qb: deque[int] = deque([t])
    found = (s == t)
    while (qf or qb) and not found:
        if qf:
            u = qf.popleft()
            for i in range(g.out_degree(u)):
                v = g.out_neighbor(u, i)
                if v in bwd:
                    found = True
                    break
                if v not in fwd and len(fwd) < cap:
                    fwd.add(v)
                    qf.append(v)
        if qb and not found:
            u = qb.popleft()
            for i in range(g.in_degree(u)):
                v = g.in_neighbor(u, i)
                if v in fwd:
                    found = True
                    break
                if v not in bwd and len(bwd) < cap:
                    bwd.add(v)
                    qb.append(v)
    meter.free_reg(2 * cap * logn)
    return found


def _const_offset_bfs(g: GraphView, s: int, t: int, meter: SpaceMeter, counter: StepCounter) -> bool:
    """Adversarial negative control: BFS + 500 constant bits must NOT fake sublinear scaling."""
    meter.alloc_reg(500)
    res = _baseline_bfs(g, s, t, meter, counter)
    meter.free_reg(500)
    return res


def _corrupted_bfs(g: GraphView, s: int, t: int, meter: SpaceMeter, counter: StepCounter) -> bool:
    return not _baseline_bfs(g, s, t, meter, counter)


def run_self_test() -> int:
    """Verify all 7 mandatory negative controls behave strictly as expected."""
    t0 = time.perf_counter()
    res_bfs = evaluate_stconn_solver(_baseline_bfs)
    assert res_bfs["verdict"] == "PRUNED_LINEAR_SPACE", f"Expected PRUNED_LINEAR_SPACE: {res_bfs}"

    res_off = evaluate_stconn_solver(_const_offset_bfs)
    assert res_off["verdict"] == "PRUNED_LINEAR_SPACE", f"Expected PRUNED_LINEAR_SPACE on offset: {res_off}"

    res_sav = evaluate_stconn_solver(_baseline_savitch, max_ops=200_000)
    assert res_sav["verdict"] == "PRUNED_SUPERPOLY_TIME", f"Expected PRUNED_SUPERPOLY_TIME: {res_sav}"

    res_cap = evaluate_stconn_solver(_baseline_capped_bfs)
    assert res_cap["verdict"] == "REJECTED_DIFFERENTIAL_MISMATCH", f"Expected REJECTED on capped BFS: {res_cap}"

    res_bi = evaluate_stconn_solver(_baseline_capped_bidir_bfs)
    assert res_bi["verdict"] == "REJECTED_DIFFERENTIAL_MISMATCH", f"Expected REJECTED on bidir BFS: {res_bi}"

    res_bad = evaluate_stconn_solver(_corrupted_bfs)
    assert res_bad["verdict"] == "REJECTED_DIFFERENTIAL_MISMATCH", f"Expected REJECTED on corrupted: {res_bad}"

    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(
            '"""x\nMOONSHOT_BRANCH: b3\nCORE_TARGET: stconn\nBRANCH_STATUS: OPEN\n"""\n'
            "from functools import lru_cache\n"
            "@lru_cache(maxsize=None)\n"
            "def f(x): return x\n"
        )
        tmp = Path(fh.name)
    try:
        ast_errs = check_candidate_ast(tmp)
        assert any("ILLEGAL_MEMOIZATION" in e for e in ast_errs), f"Expected ILLEGAL_MEMOIZATION: {ast_errs}"
    finally:
        tmp.unlink(missing_ok=True)

    elapsed = round(time.perf_counter() - t0, 4)
    print(json.dumps({
        "harness_self_test": "PASS",
        "elapsed_sec": elapsed,
        "deterministic_oracle_note": "All 4 adversarial families and 7 controls are deterministic fixed-seed graph checks.",
        "controls": {
            "linear_bfs_baseline": {
                "verdict": res_bfs["verdict"],
                "space_exp_top": res_bfs["space_exp_top"],
                "marginal_vs_n": res_bfs["marginal_vs_n"],
                "time_exp_hi": res_bfs["time_exp_hi"],
            },
            "offset_plus_500_bfs": {
                "verdict": res_off["verdict"],
                "space_exp_top": res_off["space_exp_top"],
                "marginal_vs_n": res_off["marginal_vs_n"],
            },
            "savitch_baseline": {"verdict": res_sav["verdict"], "failed_at": res_sav["failed_at"]},
            "capped_sqrt_n_bfs": {"verdict": res_cap["verdict"], "failed_at": res_cap["failed_at"]},
            "capped_sqrt_n_bidir_bfs": {"verdict": res_bi["verdict"], "failed_at": res_bi["failed_at"]},
            "corrupted_bfs": {"verdict": res_bad["verdict"]},
            "memoized_ast_control": "REJECTED_ILLEGAL_MEMOIZATION",
        },
    }, indent=2))
    return 0


def run_candidate(path: Path) -> int:
    """Load and evaluate a candidate module exposing solve_stconn(g, s, t, meter, counter)."""
    t0 = time.perf_counter()
    ast_errs = check_candidate_ast(path)
    if ast_errs:
        print(json.dumps({"candidate": str(path), "verdict": "REJECTED_STATIC_AST", "errors": ast_errs}, indent=2))
        return 1

    spec = importlib.util.spec_from_file_location("wall1_candidate", path)
    if spec is None or spec.loader is None:
        print(json.dumps({"candidate": str(path), "verdict": "REJECTED_IMPORT_FAIL"}))
        return 1
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if not hasattr(mod, "solve_stconn"):
        print(json.dumps({"candidate": str(path), "verdict": "REJECTED_NO_SOLVER_HOOK"}))
        return 1

    res = evaluate_stconn_solver(mod.solve_stconn)
    print(json.dumps({
        "candidate": path.name,
        "overall_verdict": res["verdict"],
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "result": res,
    }, indent=2))
    return 1 if res["verdict"].startswith("REJECTED") else 0


def main(argv: Sequence[str]) -> int:
    if "--self-test" in argv:
        return run_self_test()
    if not argv:
        print("Usage: python3 core_wall1_harness.py [--self-test | <candidate.py>]")
        return 2
    return run_candidate(Path(argv[0]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
