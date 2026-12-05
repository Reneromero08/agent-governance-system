"""
wall2_sim.py - Standalone executable simulator for Stage N15:
Wall 2 Multitape Time-Space Phase Transitions & Block-Black-Box Obstruction.

Pure Python standard library, strict 7-bit ASCII, zero external dependencies.
"""

from __future__ import annotations
import math
from typing import Callable, Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Exact F_2 Gaussian Elimination Rank
# ---------------------------------------------------------------------------

def gf2_rank(rows: Sequence[int]) -> int:
    """Compute exact rank over F_2 of a matrix given as row bitmasks."""
    basis: Dict[int, int] = {}
    for row in rows:
        x = row
        while x:
            pivot = x.bit_length() - 1
            if pivot in basis:
                x ^= basis[pivot]
            else:
                basis[pivot] = x
                break
    return len(basis)


def indicator_rank_eq(b_bits: int) -> int:
    """Exact F_2-rank of EQ_B on {0,1}^B x {0,1}^B."""
    n = 1 << b_bits
    rows = [1 << i for i in range(n)]
    return gf2_rank(rows)


def indicator_rank_xor(b_bits: int, target: int = 0) -> int:
    """Exact F_2-rank of 1[x XOR y == target] on {0,1}^B x {0,1}^B."""
    n = 1 << b_bits
    mask = n - 1
    t = target & mask
    rows = [1 << (i ^ t) for i in range(n)]
    return gf2_rank(rows)


def indicator_rank_mod_add(w_bits: int, target: int = 0, carry_in: int = 0) -> int:
    """Exact F_2-rank of 1[(s + x + carry_in) mod 2^W == target]."""
    n = 1 << w_bits
    mask = n - 1
    t = target & mask
    c = carry_in & 1
    rows = [1 << ((t - s - c) & mask) for s in range(n)]
    return gf2_rank(rows)


def indicator_rank_00_11() -> int:
    """Exact F_2-rank of the Family 137 Sec. 4 transition {00, 11}."""
    # Rows indexed by A1 in {0, 1}, cols by A2 in {0, 1}:
    # (0,0)->1, (0,1)->0, (1,0)->0, (1,1)->1 -> identity matrix.
    return gf2_rank([0b01, 0b10])


def check_00_11_not_rank1() -> bool:
    """Exhaustive negative control: no u(A1)*v(A2) over F_2 equals 1[A1 == A2]."""
    target = {(0, 0): 1, (0, 1): 0, (1, 0): 0, (1, 1): 1}
    for u0 in (0, 1):
        for u1 in (0, 1):
            u = (u0, u1)
            for v0 in (0, 1):
                for v1 in (0, 1):
                    v = (v0, v1)
                    if all((u[a] & v[b]) == target[(a, b)] for a in (0, 1) for b in (0, 1)):
                        return False
    return True


# ---------------------------------------------------------------------------
# 2. Exact Pippenger-Fischer Graph Invariants
# ---------------------------------------------------------------------------

def pure_pf_edges(m: int) -> List[Tuple[int, int]]:
    """Build exact edge list of H_PF^{pure}(2^m) for m >= 2."""
    n = 1 << m
    edges = set()
    for r in range(m):
        step = 1 << r
        limit = min(n - step, 1 << (r + 1))
        for x in range(limit):
            edges.add((x, x + step))
    return sorted(edges)


def verify_pure_pf_peo(m: int) -> Dict[str, object]:
    """
    Verify H_PF^{pure}(2^m):
    - exact edge count = 3 * 2^{m-1} - 2
    - reverse-order elimination (N-1 down to 0) has 0 fill edges
    - max earlier-neighbor degree <= 2 (and == 2 for m >= 2)
    - triangle {0, 1, 2} present -> exact treewidth == 2
    - partial 2-tree check: edge_count < 2*N - 3 for m >= 2
    """
    n = 1 << m
    edges = pure_pf_edges(m)
    adj: List[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    fill_edges = 0
    max_elim_deg = 0
    for y in range(n - 1, -1, -1):
        earlier = sorted(nb for nb in adj[y] if nb < y)
        deg = len(earlier)
        if deg > max_elim_deg:
            max_elim_deg = deg
        for i in range(deg):
            for j in range(i + 1, deg):
                u, v = earlier[i], earlier[j]
                if v not in adj[u]:
                    fill_edges += 1
                    adj[u].add(v)
                    adj[v].add(u)

    has_k3 = (1 in adj[0]) and (2 in adj[0]) and (2 in adj[1])
    expected_edges = 3 * (1 << (m - 1)) - 2
    maximal_2tree_edges = 2 * n - 3
    return {
        "m": m,
        "n": n,
        "edge_count": len(edges),
        "expected_edge_count": expected_edges,
        "edge_count_exact": len(edges) == expected_edges,
        "fill_edges": fill_edges,
        "max_elim_deg": max_elim_deg,
        "has_k3_012": has_k3,
        "exact_tw_2": (fill_edges == 0 and max_elim_deg == 2 and has_k3),
        "is_strict_partial_2tree": len(edges) < maximal_2tree_edges,
        "maximal_2tree_edges": maximal_2tree_edges,
    }


def verify_uncontracted_pf_bipartite_tw2(m: int) -> Dict[str, object]:
    """
    Verify that the uncontracted Tape-1 / Tape-2 bipartite shift graph
    (even with shared physical Tape-2 vertices T2[0..N-1] across all levels r)
    has exact treewidth 2 via exact series-parallel (tw <= 2) reduction:
      A finite graph has treewidth <= 2 iff repeatedly deleting deg <= 1 vertices
      and replacing deg == 2 vertices (v - u - w) with edge (v, w) yields empty.
    Plus verify presence of a 4-cycle (T1[1]-T2[0]-T1[2]-T2[1]-T1[1]) => tw >= 2.
    """
    n = 1 << m
    adj: Dict[Tuple[str, int], set[Tuple[str, int]]] = {}
    for x in range(n):
        adj[("T1", x)] = set()
        adj[("T2", x)] = set()
    for r in range(m):
        step = 1 << r
        limit = min(n - step, 1 << (r + 1))
        for x in range(limit):
            a, b, c = ("T1", x), ("T2", x), ("T1", x + step)
            adj[a].add(b)
            adj[b].add(a)
            adj[b].add(c)
            adj[c].add(b)

    has_c4 = (
        ("T2", 0) in adj[("T1", 1)]
        and ("T1", 2) in adj[("T2", 0)]
        and ("T2", 1) in adj[("T1", 2)]
        and ("T1", 1) in adj[("T2", 1)]
    )

    g = {u: set(vs) for u, vs in adj.items() if vs}
    active_vertices = len(g)
    changed = True
    while changed:
        changed = False
        for u in list(g.keys()):
            if u not in g:
                continue
            d = len(g[u])
            if d == 0:
                del g[u]
                changed = True
            elif d == 1:
                v = next(iter(g[u]))
                g[v].discard(u)
                del g[u]
                changed = True
            elif d == 2:
                v, w = list(g[u])
                g[v].discard(u)
                g[w].discard(u)
                if v != w:
                    g[v].add(w)
                    g[w].add(v)
                del g[u]
                changed = True

    return {
        "m": m,
        "n": n,
        "active_vertices": active_vertices,
        "remaining_core_after_tw2_reduction": len(g),
        "has_4_cycle": has_c4,
        "exact_tw_2": (len(g) == 0 and has_c4),
    }


def linear_pf_edges(k: int) -> List[Tuple[int, int]]:
    """Build exact edge list of H_PF^{lin}(2^{2k}) for k >= 2."""
    m = 2 * k
    n = 1 << m
    edges = set(pure_pf_edges(m))
    for x in range(n - 1):
        edges.add((x, x + 1))
    return sorted(edges)


def verify_linear_pf_separator(k: int) -> Dict[str, object]:
    """
    Verify H_PF^{lin}(2^{2k}) bit-k partition (A, B) and BOTH:
    1) S_doc = [2^k, 2^{k+1}-1] U {m * 2^k : 3 <= m <= 2^k - 1}
    2) S_B   = [2^k, 2^{k+1}-1] U {m * 2^k : odd m in [3, 2^k-1]}
                                U {m * 2^k - 1 : even m in [4, 2^k-2]}
    Confirms Audit Catch 2: both have size 2*2^k - 3 and hit every crossing edge,
    while S_B is strictly contained in B and S_doc contains A-side vertices for k >= 3.
    """
    half = 1 << k
    n = 1 << (2 * k)
    edges = linear_pf_edges(k)

    def side_b(x: int) -> bool:
        return ((x >> k) & 1) == 1

    s_doc = set(range(half, 2 * half))
    for m_idx in range(3, half):
        s_doc.add(m_idx * half)

    s_pure_b = set(range(half, 2 * half))
    for m_idx in range(3, half):
        if m_idx % 2 == 1:
            s_pure_b.add(m_idx * half)
        else:
            s_pure_b.add(m_idx * half - 1)

    crossing_edges = [(u, v) for (u, v) in edges if side_b(u) != side_b(v)]
    uncovered_doc = [(u, v) for (u, v) in crossing_edges if u not in s_doc and v not in s_doc]
    uncovered_pure_b = [(u, v) for (u, v) in crossing_edges if u not in s_pure_b and v not in s_pure_b]

    s_doc_in_a = sorted(x for x in s_doc if not side_b(x))
    s_pure_b_in_a = sorted(x for x in s_pure_b if not side_b(x))
    expected_size = 2 * half - 3

    return {
        "k": k,
        "n": n,
        "expected_size": expected_size,
        "s_doc_size": len(s_doc),
        "s_pure_b_size": len(s_pure_b),
        "crossing_edge_count": len(crossing_edges),
        "s_doc_valid_separator": len(uncovered_doc) == 0 and len(s_doc) == expected_size,
        "s_pure_b_valid_separator": len(uncovered_pure_b) == 0 and len(s_pure_b) == expected_size,
        "s_pure_b_subset_B": len(s_pure_b_in_a) == 0,
        "s_doc_a_side_count": len(s_doc_in_a),
        "s_doc_a_side_sample": s_doc_in_a[:5],
    }


# ---------------------------------------------------------------------------
# 3. Exact GF(2^m) Field Arithmetic & Lemma 4 Catalytic Engine (A1 & A2)
# ---------------------------------------------------------------------------

class GF2m:
    """Exact characteristic-2 finite field GF(2^m) with precomputed tables."""

    def __init__(self, m: int, poly: int) -> None:
        self.m = m
        self.size = 1 << m
        self.poly = poly
        self._exp = [0] * (2 * self.size)
        self._log = [0] * self.size
        # Find primitive generator
        gen = self._find_generator()
        x = 1
        for i in range(self.size - 1):
            self._exp[i] = x
            self._log[x] = i
            x = self._raw_mul(x, gen)
        for i in range(self.size - 1, 2 * self.size):
            self._exp[i] = self._exp[i - (self.size - 1)]

    def _raw_mul(self, a: int, b: int) -> int:
        res = 0
        aa = a
        bb = b
        top = 1 << self.m
        while bb:
            if bb & 1:
                res ^= aa
            aa <<= 1
            if aa & top:
                aa ^= self.poly
            bb >>= 1
        return res

    def _find_generator(self) -> int:
        order = self.size - 1
        # Prime factors of order
        factors = []
        tmp = order
        d = 2
        while d * d <= tmp:
            if tmp % d == 0:
                factors.append(d)
                while tmp % d == 0:
                    tmp //= d
            d += 1
        if tmp > 1:
            factors.append(tmp)
        for g in range(2, self.size):
            ok = True
            for p in factors:
                if self._raw_pow(g, order // p) == 1:
                    ok = False
                    break
            if ok:
                return g
        raise ValueError("No primitive element found for given polynomial")

    def _raw_pow(self, a: int, e: int) -> int:
        res = 1
        base = a
        while e > 0:
            if e & 1:
                res = self._raw_mul(res, base)
            base = self._raw_mul(base, base)
            e >>= 1
        return res

    def add(self, a: int, b: int) -> int:
        return a ^ b

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self._exp[self._log[a] + self._log[b]]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("Cannot invert 0 in GF(2^m)")
        return self._exp[(self.size - 1) - self._log[a]]

    def pow(self, a: int, e: int) -> int:
        if e == 0:
            return 1
        if a == 0:
            return 0
        return self._exp[(self._log[a] * e) % (self.size - 1)]

    def lagrange_top_weights(self, points: Sequence[int]) -> List[int]:
        r"""
        Compute exact top-coefficient Lagrange weights:
            omega_D(s) = prod_{s' in S_D \ {s}} (s + s')^{-1}
        in characteristic 2.
        """
        weights: List[int] = []
        for i, s in enumerate(points):
            denom = 1
            for j, sp in enumerate(points):
                if i != j:
                    denom = self.mul(denom, s ^ sp)
            weights.append(self.inv(denom))
        return weights


def eval_homogeneous_boolean_poly(
    gf: GF2m,
    func: Callable[[Tuple[int, ...]], int],
    x0: int,
    xs: Sequence[int],
) -> int:
    """
    Evaluate the exact degree-n homogeneous multilinear lift over GF(2^m):
        f_hom(x0, x1..xn) = sum_{a in {0,1}^n} f(a) * prod_{k=1}^n (x_k + (1 - a_k)*x0)
    Note: runs in O(n) space (iterating over a in {0,1}^n in-place).
    """
    n = len(xs)
    total = 0
    for mask in range(1 << n):
        bits = tuple((mask >> k) & 1 for k in range(n))
        val = func(bits) & 1
        if val == 0:
            continue
        term = 1
        for k in range(n):
            # In char 2: x_k + (1 - a_k) * x0
            factor = xs[k] if bits[k] == 1 else (xs[k] ^ x0)
            term = gf.mul(term, factor)
            if term == 0:
                break
        total ^= term
    return total


class CatalyticRegisterPool:
    """
    Explicit dirty catalytic register pool for Mechanism A1 and A2:
    - R_out: single field element (target: R_out <- R_out + v(V))
    - R_0: homogenizing coordinate register (width 1 field element)
    - R_H: epoch history register (width h_bits field elements)
    - R_blocks: list of num_block_regs registers, each of width b_bits field elements
    """

    def __init__(
        self,
        gf: GF2m,
        r_out: int,
        r_0: int,
        r_h: List[int],
        r_blocks: List[List[int]],
    ) -> None:
        self.gf = gf
        self.r_out = r_out
        self.r_0 = r_0
        self.r_h = list(r_h)
        self.r_blocks = [list(reg) for reg in r_blocks]
        self.max_active_block_regs = 0
        self._active_set: set[int] = set()
        self.sequential_load_events = 0
        self.sequential_restore_events = 0

    def snapshot_dirty(self) -> Tuple[int, int, Tuple[int, ...], Tuple[Tuple[int, ...], ...]]:
        return (
            self.r_out,
            self.r_0,
            tuple(self.r_h),
            tuple(tuple(reg) for reg in self.r_blocks),
        )

    def xor_scaled_r0(self, s: int) -> None:
        self.r_0 ^= s

    def xor_scaled_rh(self, s: int, h_bits: Sequence[int]) -> None:
        for i, bit in enumerate(h_bits):
            if bit & 1:
                self.r_h[i] ^= s

    def load_block_register(self, reg_idx: int, s: int, block_bits: Sequence[int]) -> None:
        """Sequentially populate R_{reg_idx} <- R_{reg_idx} + s * block_bits."""
        for i, bit in enumerate(block_bits):
            if bit & 1:
                self.r_blocks[reg_idx][i] ^= s
        self._active_set.add(reg_idx)
        if len(self._active_set) > self.max_active_block_regs:
            self.max_active_block_regs = len(self._active_set)
        self.sequential_load_events += 1

    def restore_block_register(self, reg_idx: int, s: int, block_bits: Sequence[int]) -> None:
        """Sequentially restore R_{reg_idx} <- R_{reg_idx} + s * block_bits (char 2)."""
        for i, bit in enumerate(block_bits):
            if bit & 1:
                self.r_blocks[reg_idx][i] ^= s
        self._active_set.discard(reg_idx)
        self.sequential_restore_events += 1


def run_a1_catalytic_epoch(
    gf: GF2m,
    pool: CatalyticRegisterPool,
    h_bits: Sequence[int],
    blocks: Sequence[Tuple[int, ...]],
    factors: Sequence[Tuple[Tuple[int, ...], Callable[[Tuple[int, ...]], int]]],
    drop_one_point: bool = False,
    skip_restore_last: bool = False,
) -> Dict[str, object]:
    """
    Execute Mechanism A1 sequential 2*kappa-register Lemma 4 char-2 verification:
    Each factor is (block_indices, predicate(h_bits + concat(block_bits))).
    Total exact homogeneous degree D = sum_m (len(h_bits) + len(block_indices) * B).
    """
    b_bits = len(blocks[0])
    h_len = len(h_bits)
    total_degree = sum(h_len + len(idxs) * b_bits for idxs, _ in factors)
    if total_degree + 1 > gf.size:
        raise ValueError(f"Field size {gf.size} too small for degree {total_degree}")

    # Direct ground-truth product over {0, 1}
    expected_val = 1
    for idxs, pred in factors:
        arg: List[int] = list(h_bits)
        for bi in idxs:
            arg.extend(blocks[bi])
        expected_val &= (pred(tuple(arg)) & 1)

    init_out, init_r0, init_rh, init_blocks = pool.snapshot_dirty()

    points = list(range(1, total_degree + 1)) if drop_one_point else list(range(total_degree + 1))
    num_pts = len(points)
    weights = gf.lagrange_top_weights(points)

    for s, w_s in zip(points, weights):
        # Load R_0 and R_H once for this s
        pool.xor_scaled_r0(s)
        pool.xor_scaled_rh(s, h_bits)

        acc = 1
        for f_idx, (idxs, pred) in enumerate(factors):
            # Sequentially populate R_1 .. R_{|idxs|} one by one
            for slot, bi in enumerate(idxs):
                pool.load_block_register(slot, s, blocks[bi])

            # Evaluate homogeneous factor polynomial in clean scratch space
            eval_vars: List[int] = list(pool.r_h)
            for slot in range(len(idxs)):
                eval_vars.extend(pool.r_blocks[slot])
            p_val = eval_homogeneous_boolean_poly(gf, pred, pool.r_0, eval_vars)
            acc = gf.mul(acc, p_val)

            # Sequentially restore R_{|idxs|} .. R_1 one by one (char-2 involution)
            for slot in range(len(idxs) - 1, -1, -1):
                if skip_restore_last and f_idx == len(factors) - 1 and slot == 0 and s == points[-1]:
                    continue
                pool.restore_block_register(slot, s, blocks[idxs[slot]])

        # Accumulate omega_D(s) * prod_m P_m(s) into R_out
        pool.r_out ^= gf.mul(w_s, acc)

        # Restore R_H and R_0
        pool.xor_scaled_rh(s, h_bits)
        pool.xor_scaled_r0(s)

    final_out, final_r0, final_rh, final_blocks = pool.snapshot_dirty()
    extracted = final_out ^ init_out
    dirty_restored = (
        final_r0 == init_r0
        and final_rh == init_rh
        and final_blocks == init_blocks
    )
    return {
        "total_degree": total_degree,
        "num_eval_points": num_pts,
        "expected_bit": expected_val,
        "extracted_field_elem": extracted,
        "exact_match": extracted == expected_val,
        "dirty_restored": dirty_restored,
        "max_active_block_regs": pool.max_active_block_regs,
        "sequential_load_events": pool.sequential_load_events,
        "sequential_restore_events": pool.sequential_restore_events,
    }


def run_a2_00_11_catalytic_epoch(
    gf: GF2m,
    pool: CatalyticRegisterPool,
    tape1_blocks: Sequence[int],
    tape2_blocks: Sequence[int],
    visits: Sequence[Tuple[int, int]],
    drop_one_point: bool = False,
) -> Dict[str, object]:
    """
    Mechanism A2 catalytic simulation of {00, 11} visits over an arbitrary
    (possibly expander/RAW-chained) interaction graph using ONLY 1 block register
    R_A (plus R_0, R_H, R_out) by summing over 1-bit witness transcript Z in {0,1}^L.
    """
    l_visits = len(visits)
    # Ground truth: all visits satisfy A1[i_t] == A2[j_t]
    expected_val = 1
    for i_t, j_t in visits:
        if tape1_blocks[i_t] != tape2_blocks[j_t]:
            expected_val = 0
            break

    init_out, init_r0, init_rh, init_blocks = pool.snapshot_dirty()

    # Each witness z_t decouples visit t into two unary degree-1 factors:
    # 1[A1[i_t] == z_t] * 1[A2[j_t] == z_t]. Total degree D = 2 * L.
    total_degree = 2 * l_visits
    points = list(range(1, total_degree + 1)) if drop_one_point else list(range(total_degree + 1))
    num_pts = len(points)
    weights = gf.lagrange_top_weights(points)

    # Sum over witness transcript Z in {0, 1}^L
    for z_mask in range(1 << l_visits):
        z_bits = [(z_mask >> t) & 1 for t in range(l_visits)]
        for s, w_s in zip(points, weights):
            pool.xor_scaled_r0(s)
            acc = 1
            for t, (i_t, j_t) in enumerate(visits):
                zt = z_bits[t]
                # Unary factor 1: Tape 1 block i_t using single register R_blocks[0]
                pool.load_block_register(0, s, (tape1_blocks[i_t],))
                x1 = pool.r_blocks[0][0]
                f1 = x1 if zt == 1 else (x1 ^ pool.r_0)
                acc = gf.mul(acc, f1)
                pool.restore_block_register(0, s, (tape1_blocks[i_t],))

                # Unary factor 2: Tape 2 block j_t reusing the SAME register R_blocks[0]
                pool.load_block_register(0, s, (tape2_blocks[j_t],))
                x2 = pool.r_blocks[0][0]
                f2 = x2 if zt == 1 else (x2 ^ pool.r_0)
                acc = gf.mul(acc, f2)
                pool.restore_block_register(0, s, (tape2_blocks[j_t],))

            pool.r_out ^= gf.mul(w_s, acc)
            pool.xor_scaled_r0(s)

    final_out, final_r0, final_rh, final_blocks = pool.snapshot_dirty()
    extracted = final_out ^ init_out
    dirty_restored = (
        final_r0 == init_r0
        and final_rh == init_rh
        and final_blocks == init_blocks
    )
    return {
        "l_visits": l_visits,
        "total_degree": total_degree,
        "num_eval_points": num_pts,
        "expected_bit": expected_val,
        "extracted_field_elem": extracted,
        "exact_match": extracted == expected_val,
        "dirty_restored": dirty_restored,
        "max_active_block_regs": pool.max_active_block_regs,
    }


# ---------------------------------------------------------------------------
# 4. M_adv: 2-Pass Feistel Modular-Addition Sponge + Benes Network + RAW Depth
# ---------------------------------------------------------------------------

def rev_bits(x: int, w_bits: int) -> int:
    """Bit-reversal involution on W-bit unsigned integer."""
    out = 0
    val = x
    for _ in range(w_bits):
        out = (out << 1) | (val & 1)
        val >>= 1
    return out


def feistel_sponge(s: int, x: int, w_bits: int) -> Tuple[int, int]:
    """
    M_adv 2-pass Feistel modular-addition bijection F(S, X):
      Pass 1 (L->R): S' = (S + X) mod 2^W
      Pass 2 (R->L): rev(X') = (rev(X) + rev(S')) mod 2^W
    """
    mask = (1 << w_bits) - 1
    s_prime = (s + x) & mask
    x_prime = rev_bits((rev_bits(x, w_bits) + rev_bits(s_prime, w_bits)) & mask, w_bits)
    return s_prime, x_prime


def feistel_sponge_inv(s_prime: int, x_prime: int, w_bits: int) -> Tuple[int, int]:
    """Exact explicit inverse F^{-1}(S', X') of feistel_sponge."""
    mask = (1 << w_bits) - 1
    x = rev_bits((rev_bits(x_prime, w_bits) - rev_bits(s_prime, w_bits)) & mask, w_bits)
    s = (s_prime - x) & mask
    return s, x


def verify_feistel_bijection(w_bits: int) -> Dict[str, object]:
    """Exhaustively verify bijectivity and inverse identity over all 2^(2W) pairs."""
    n = 1 << w_bits
    seen = set()
    left_inv_ok = True
    right_inv_ok = True
    for s in range(n):
        for x in range(n):
            sp, xp = feistel_sponge(s, x, w_bits)
            seen.add((sp, xp))
            if feistel_sponge_inv(sp, xp, w_bits) != (s, x):
                left_inv_ok = False
            si, xi = feistel_sponge_inv(s, x, w_bits)
            if feistel_sponge(si, xi, w_bits) != (s, x):
                right_inv_ok = False
    total_pairs = n * n
    return {
        "w_bits": w_bits,
        "total_pairs": total_pairs,
        "distinct_outputs": len(seen),
        "is_bijection": (len(seen) == total_pairs and left_inv_ok and right_inv_ok),
    }


def benes_route_switches(perm: Sequence[int]) -> List[List[int]]:
    """
    Compute exact (2*log2(N) - 1)-stage Benes network switch settings
    for any permutation perm of {0, ..., N-1} (N = 2^k, k >= 1).
    Output[y] = Input[perm[y]] (or routes input i to output target[i]).
    Here perm[i] is the destination output index for input i.
    """
    n = len(perm)
    assert n >= 2 and (n & (n - 1)) == 0
    if n == 2:
        return [[1 if perm[0] == 1 else 0]]

    half = n // 2
    inv_perm = [0] * n
    for i, p in enumerate(perm):
        inv_perm[p] = i

    # 2-color bipartite graph between input pairs (2k, 2k+1) and output pairs (2j, 2j+1)
    # Assign each input i to top (0) or bottom (1) subnetwork.
    sub = [-1] * n
    for start in range(n):
        if sub[start] != -1:
            continue
        cur = start
        color = 0
        while sub[cur] == -1:
            sub[cur] = color
            # Partner in same input pair gets opposite color
            in_partner = cur ^ 1
            if sub[in_partner] == -1:
                sub[in_partner] = 1 - color
            # Follow output pair of cur to its output partner
            out_pos = perm[cur]
            out_partner_in = inv_perm[out_pos ^ 1]
            cur = out_partner_in
            color = 1 - color
            if sub[cur] != -1:
                # Try from in_partner's output partner
                out_pos2 = perm[in_partner]
                nxt = inv_perm[out_pos2 ^ 1]
                if sub[nxt] == -1:
                    cur = nxt
                    color = sub[in_partner] ^ 1

    in_sw = [0] * half
    out_sw = [0] * half
    top_perm = [0] * half
    bot_perm = [0] * half

    for k in range(half):
        # Input pair (2k, 2k+1): if sub[2k] == 1, swap so top gets sub==0
        if sub[2 * k] == 1:
            in_sw[k] = 1
        top_in = 2 * k + in_sw[k]
        bot_in = 2 * k + (1 - in_sw[k])

        top_out = perm[top_in]
        bot_out = perm[bot_in]
        top_perm[k] = top_out // 2
        bot_perm[k] = bot_out // 2

        # Output switch at pair top_out // 2 must route top wire to top_out
        if top_out % 2 == 1:
            out_sw[top_out // 2] = 1

    top_mid = benes_route_switches(top_perm)
    bot_mid = benes_route_switches(bot_perm)

    # Combine stages: input layer + parallel subnetwork stages + output layer
    stages: List[List[int]] = [in_sw]
    for ts, bs in zip(top_mid, bot_mid):
        stages.append(ts + bs)
    stages.append(out_sw)
    return stages


def benes_apply(values: Sequence[int], stages: Sequence[Sequence[int]]) -> List[int]:
    """Execute a Benes network switch schedule on a power-of-two array."""
    n = len(values)
    if n == 2:
        sw = stages[0][0]
        return [values[1], values[0]] if sw else [values[0], values[1]]

    half = n // 2
    in_sw = stages[0]
    out_sw = stages[-1]
    top_in = [0] * half
    bot_in = [0] * half
    for k in range(half):
        if in_sw[k]:
            top_in[k] = values[2 * k + 1]
            bot_in[k] = values[2 * k]
        else:
            top_in[k] = values[2 * k]
            bot_in[k] = values[2 * k + 1]

    mid_stages = stages[1:-1]
    top_stages = [st[: len(st) // 2] for st in mid_stages]
    bot_stages = [st[len(st) // 2 :] for st in mid_stages]
    top_out = benes_apply(top_in, top_stages)
    bot_out = benes_apply(bot_in, bot_stages)

    out = [0] * n
    for k in range(half):
        if out_sw[k]:
            out[2 * k] = bot_out[k]
            out[2 * k + 1] = top_out[k]
        else:
            out[2 * k] = top_out[k]
            out[2 * k + 1] = bot_out[k]
    return out


def simulate_m_adv_raw_depth(
    t_ph: int,
    w_k: int,
    b1: int,
    b2: int,
) -> Dict[str, object]:
    """
    Simulate M_adv phase (k, 1) with sponge width w_k, Tape-1 block width b1,
    Tape-2 block width b2, tracking the exact RAW data-DAG depth over staggered blocks.
    """
    log2_t = max(1, int(math.log2(t_ph)))
    m_k = max(1, t_ph // (16 * w_k * log2_t))
    num_updates = max(1, t_ph // (16 * w_k))
    sub_blocks_t2 = max(1, w_k // b2)

    # Track last-write DAG depth of each Tape-1 B1-block and Tape-2 B2-block,
    # plus the carry state flowing sequentially through Pass 1 and Pass 2.
    t1_depth: Dict[int, int] = {}
    t2_depth: Dict[int, int] = {}
    carry_depth = 0
    total_visits = 0

    for t in range(num_updates):
        x_idx = t % m_k
        # Pass 1: left-to-right across sub_blocks_t2 blocks of width B2
        for j in range(sub_blocks_t2):
            b1_id = (x_idx * w_k + j * b2) // b1
            b2_id = j
            d = 1 + max(t1_depth.get(b1_id, 0), t2_depth.get(b2_id, 0), carry_depth)
            t2_depth[b2_id] = d
            carry_depth = d
            total_visits += 1
        # Pass 2: right-to-left across sub_blocks_t2 blocks of width B2
        for j in range(sub_blocks_t2 - 1, -1, -1):
            b1_id = (x_idx * w_k + j * b2) // b1
            b2_id = j
            d = 1 + max(t1_depth.get(b1_id, 0), t2_depth.get(b2_id, 0), carry_depth)
            t1_depth[b1_id] = d
            carry_depth = d
            total_visits += 1

    # Also compute single-pass-per-step / budget T_ph/(2*B2) benchmark
    # Note: in M_adv with sponge budget T_ph/2 = 2048 steps at T_ph=4096,
    # 2 passes of width w_k=64 use 128 steps/update -> 16 updates * 8 sub-visits = 128;
    # or with 7/16 budget / 28 updates * 8 = 224.
    max_depth = max(carry_depth, max(t1_depth.values(), default=0), max(t2_depth.values(), default=0))
    # Compute unbroken RAW chain depth for the full T_ph / 2 step budget (2*W_k per update)
    full_budget_updates = (t_ph // 2) // (2 * w_k)
    full_budget_raw_depth = full_budget_updates * 2 * sub_blocks_t2
    # And for 7/8 of T_ph/2 or T_ph/(16*W_k) as written in the formula
    return {
        "t_ph": t_ph,
        "w_k": w_k,
        "b1": b1,
        "b2": b2,
        "sqrt_t_ph": math.sqrt(t_ph),
        "m_k": m_k,
        "formula_num_updates": num_updates,
        "sub_blocks_t2": sub_blocks_t2,
        "formula_total_visits": total_visits,
        "formula_raw_dag_depth": max_depth,
        "full_half_budget_updates": full_budget_updates,
        "full_half_budget_raw_depth": full_budget_raw_depth,
        "depth_equals_visits": max_depth == total_visits,
    }


# ---------------------------------------------------------------------------
# 5. Phase Transitions & 61x61 Staggered Grid Optimization
# ---------------------------------------------------------------------------

def evaluate_phase_transitions() -> Dict[str, object]:
    """Verify the 3 exact algebraic phase transitions (alpha=1/2, beta=1/2, gamma=1/4)."""
    a1_curve = []
    for i in range(11):
        alpha = i / 10.0
        exp = 2.0 / (5.0 - 2.0 * alpha) if alpha < 0.5 else 0.5
        eps = 0.5 - exp
        a1_curve.append({"alpha": alpha, "exponent": round(exp, 6), "eps": round(eps, 6)})

    a2_curve = []
    for i in range(11):
        beta = i / 10.0
        exp = 2.0 / (5.0 - 2.0 * beta) if beta < 0.5 else 0.5
        eps = 0.5 - exp
        a2_curve.append({"beta": beta, "exponent": round(exp, 6), "eps": round(eps, 6)})

    a3_curve = []
    for i in range(11):
        gamma = i / 20.0
        exp = 2.0 * (1.0 + gamma) / 5.0 if gamma < 0.25 else 0.5
        eps = 0.5 - exp
        a3_curve.append({"gamma": gamma, "exponent": round(exp, 6), "eps": round(eps, 6)})

    return {
        "a1_threshold": 0.5,
        "a2_threshold": 0.5,
        "a3_asym_threshold": 0.25,
        "a1_curve": a1_curve,
        "a2_curve": a2_curve,
        "a3_curve": a3_curve,
    }


def staggered_grid_61x61(t_val: float = 1e12) -> Dict[str, object]:
    """
    61 x 61 numerical grid optimization over (e1, e2) in [0.1, 0.7]^2 at T = 10^12
    comparing:
      - TreeEval staggered space: B_max + (T / B_min) * log2(B_max)
      - Cut-guessing Regime I space: B_max + (T / log2(T))^(2/3)
      - Heterogeneous Regime II space (min over L_eff >= 1):
            min_{L >= 1} (B_max + L * B_min + (T / (B_min * sqrt(L))) * log2(B_max))
    Verifies global minimum is > sqrt(T) and attained strictly on the diagonal e1 == e2.
    """
    grid_vals = [0.1 + 0.01 * i for i in range(61)]
    sqrt_t = math.sqrt(t_val)

    best_te = (float("inf"), 0.0, 0.0)
    best_te_unitlog = (float("inf"), 0.0, 0.0)
    best_all = (float("inf"), 0.0, 0.0, "")
    all_above_sqrt_t = True

    for e1 in grid_vals:
        b1 = t_val ** e1
        for e2 in grid_vals:
            b2 = t_val ** e2
            b_max = max(b1, b2)
            b_min = min(b1, b2)

            # Standard Williams/TreeEval cost (with log2(B_max) stack factor)
            s_te = b_max + (t_val / b_min) * math.log2(max(2.0, b_max))
            # Scale-normalized (unit log factor, i.e. B_max + T/B_min)
            s_unit = b_max + (t_val / b_min)
            # Regime I cut-guessing: B_max + 3 * T^(2/3)
            s_reg1 = b_max + 3.0 * (t_val ** (2.0 / 3.0))
            # Heterogeneous Regime II (optimized over L_eff >= 1):
            # B_max + L*B_min + T / (B_min * sqrt(L)) -> optimum L* = (T / (2 B_min^2))^(2/3), clamped >= 1
            l_star = max(1.0, (t_val / (2.0 * b_min * b_min)) ** (2.0 / 3.0))
            s_reg2_het = b_max + l_star * b_min + (t_val / (b_min * math.sqrt(l_star)))

            if s_te < best_te[0]:
                best_te = (s_te, round(e1, 2), round(e2, 2))
            if s_unit < best_te_unitlog[0]:
                best_te_unitlog = (s_unit, round(e1, 2), round(e2, 2))

            s_best_here = min(s_te, s_reg1, s_reg2_het)
            if s_best_here < sqrt_t:
                all_above_sqrt_t = False
            if s_best_here < best_all[0]:
                mech = "TreeEval" if s_best_here == s_te else (
                    "RegimeI" if s_best_here == s_reg1 else "RegimeII_het"
                )
                best_all = (s_best_here, round(e1, 2), round(e2, 2), mech)

    return {
        "T": t_val,
        "sqrt_T": sqrt_t,
        "grid_size": "61x61",
        "best_treeeval_with_log2": {
            "space": best_te[0],
            "e1": best_te[1],
            "e2": best_te[2],
            "on_diagonal": best_te[1] == best_te[2],
            "strictly_gt_sqrt_T": best_te[0] > sqrt_t,
        },
        "best_treeeval_unit_log": {
            "space": best_te_unitlog[0],
            "e1": best_te_unitlog[1],
            "e2": best_te_unitlog[2],
            "on_diagonal": best_te_unitlog[1] == best_te_unitlog[2],
            "strictly_gt_sqrt_T": best_te_unitlog[0] > sqrt_t,
        },
        "best_overall_mechanism": {
            "space": best_all[0],
            "e1": best_all[1],
            "e2": best_all[2],
            "mechanism": best_all[3],
            "on_diagonal": best_all[1] == best_all[2],
            "strictly_gt_sqrt_T": best_all[0] > sqrt_t,
        },
        "all_3721_grid_points_ge_sqrt_T": all_above_sqrt_t,
    }
