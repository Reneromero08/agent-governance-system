"""
Stage N13-B: Executable Catalytic RAM Simulator & Verification Suite
for Deterministic Catalytic Logspace Directed STCONN & All-Pairs Transitive Closure.

Implements and exhaustively verifies:
  - Negative Control 1: p-path Diamond Gadgets (proving raw (I+A)^n mod p fails)
  - Positive Control 1: Ground-Truth Directed Graph Suite (n = 4..16)
  - Deterministic Binary-Search Strided-Shift Register Validation Lemma
  - Algorithm A0: Standalone 8-Step Indirect-Address Boolean FiniteDiff (4(r+1) calls/level)
  - Algorithm A1: Fused Telescoping 2(r+1)-Call Indirect-Address Boolean FiniteDiff
                  (both prime Z_p and exact power-of-2 Z_{2^b} with r!-kept)
  - Algorithm A2: Non-Restoring 5-Step + Binary Squaring Tree (2r calls/level over Z_{2^b})
  - Algorithm A3: 2-Stage CRT Telescoping 4(r+1)-Call over Raw Binary Words
                  (achieving n^{omega+1+o(1)} time, n^{omega+o(1)} / n^{2+o(1)} cat space)
  - Algorithm B1: Multi-Modulus CRT Matrix Powering
  - Algorithm B2: CRT-Cook-Pyne (deterministic O~(n^2 m) time, O~(n) catalytic space)
  - Exact Pareto Frontier & Crossover Analysis vs Cook-Pyne (ITCS 2026) & arXiv:2610.24377v1

Every algorithm starts from arbitrary random/adversarial dirty catalytic memory
and asserts bit-exact restoration of EVERY single catalytic word upon termination.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Number-Theoretic Helpers (all small-space deterministic)
# ---------------------------------------------------------------------------

def is_prime(x: int) -> bool:
    if x < 2:
        return False
    if x < 4:
        return True
    if x % 2 == 0 or x % 3 == 0:
        return False
    d = 5
    while d * d <= x:
        if x % d == 0 or x % (d + 2) == 0:
            return False
        d += 6
    return True


def next_prime(min_val: int) -> int:
    x = max(2, min_val)
    while not is_prime(x):
        x += 1
    return x


def primes_above_with_product_gt(min_exclusive: int, target_exclusive: int) -> List[int]:
    """Return smallest list of primes > min_exclusive whose product > target_exclusive."""
    primes: List[int] = []
    prod = 1
    cand = max(2, min_exclusive + 1)
    while prod <= target_exclusive:
        if is_prime(cand):
            primes.append(cand)
            prod *= cand
        cand += 1
    return primes


def v2_factorial(r: int) -> int:
    """2-adic valuation of r! (Legendre formula)."""
    v = 0
    p2 = 2
    while p2 <= r:
        v += r // p2
        p2 *= 2
    return v


def odd_part_factorial(r: int) -> int:
    f = math.factorial(r)
    return f >> v2_factorial(r)


def modinv(a: int, m: int) -> int:
    return pow(a % m, -1, m)


def next_pow2_gt(x: int) -> int:
    b = 1
    while (1 << b) <= x:
        b += 1
    return 1 << b


# ---------------------------------------------------------------------------
# Graph Ground Truth & Test Suite (Positive & Negative Controls)
# ---------------------------------------------------------------------------

def floyd_warshall_reachability(adj: List[List[int]]) -> List[List[int]]:
    """Exact reflexive-transitive closure B[i][j] in {0, 1}."""
    n = len(adj)
    reach = [[1 if (i == j or adj[i][j] != 0) else 0 for j in range(n)] for i in range(n)]
    for k in range(n):
        for i in range(n):
            if reach[i][k]:
                row_i = reach[i]
                row_k = reach[k]
                for j in range(n):
                    if row_k[j]:
                        row_i[j] = 1
    return reach


def mat_mul_int(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
    n = len(A)
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        row_a = A[i]
        row_c = C[i]
        for k in range(n):
            aik = row_a[k]
            if aik:
                row_b = B[k]
                for j in range(n):
                    row_c[j] += aik * row_b[j]
    return C


def mat_pow_int(A: List[List[int]], exp: int) -> List[List[int]]:
    n = len(A)
    res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = [row[:] for row in A]
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul_int(res, base)
        e >>= 1
        if e > 0:
            base = mat_mul_int(base, base)
    return res


def mat_mul_mod(A: List[List[int]], B: List[List[int]], mod: int) -> List[List[int]]:
    n = len(A)
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        row_a = A[i]
        row_c = C[i]
        for k in range(n):
            aik = row_a[k]
            if aik:
                row_b = B[k]
                for j in range(n):
                    row_c[j] = (row_c[j] + aik * row_b[j]) % mod
    return C


def mat_pow_mod(A: List[List[int]], exp: int, mod: int) -> List[List[int]]:
    n = len(A)
    res = [[1 % mod if i == j else 0 for j in range(n)] for i in range(n)]
    base = [[x % mod for x in row] for row in A]
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul_mod(res, base, mod)
        e >>= 1
        if e > 0:
            base = mat_mul_mod(base, base, mod)
    return res


def i_plus_a(adj: List[List[int]]) -> List[List[int]]:
    n = len(adj)
    return [[1 if (i == j or adj[i][j] != 0) else 0 for j in range(n)] for i in range(n)]


def build_p_path_diamond(p: int, k: int = 1, extra_isolated: int = 0) -> Tuple[List[List[int]], int, int]:
    """
    Build simple directed diamond gadget G(p, k):
      - source s = 0
      - m_mid = k * p intermediate vertices 1 .. k*p
      - target t = k*p + 1
      - edges: (s, u) and (u, t) for every intermediate vertex u
      - optional isolated padding vertices
    Exact walk count:
      ((I + A)^L)[s][t] = k * p * C(L, 2) == 0 (mod p) for EVERY L >= 1!
      (A^2)[s][t] = k * p == 0 (mod p)!
    Yet true reachability s -> t is 1 (path s -> 1 -> t).
    """
    m_mid = k * p
    n = m_mid + 2 + extra_isolated
    s = 0
    t = m_mid + 1
    adj = [[0] * n for _ in range(n)]
    for u in range(1, m_mid + 1):
        adj[s][u] = 1
        adj[u][t] = 1
    return adj, s, t


def build_two_stage_diamond(p1: int, p2: int) -> Tuple[List[List[int]], int, int]:
    """
    Build 2-stage diamond gadget with p1 vertices in layer 1 and p2 in layer 2:
      - s = 0
      - layer 1: 1 .. p1
      - layer 2: p1+1 .. p1+p2
      - t = p1 + p2 + 1
      - edges: s -> layer 1 (all), layer 1 -> layer 2 (complete bipartite), layer 2 -> t (all)
    Exact walk count:
      ((I + A)^L)[s][t] = p1 * p2 * C(L, 3) == 0 (mod p1) AND == 0 (mod p2) for EVERY L >= 1!
    """
    n = p1 + p2 + 2
    s = 0
    t = p1 + p2 + 1
    adj = [[0] * n for _ in range(n)]
    for u in range(1, p1 + 1):
        adj[s][u] = 1
        for v in range(p1 + 1, p1 + p2 + 1):
            adj[u][v] = 1
    for v in range(p1 + 1, p1 + p2 + 1):
        adj[v][t] = 1
    return adj, s, t


def build_ground_truth_suite() -> List[Dict]:
    """Deterministic positive & negative control directed graph suite (n = 4..16)."""
    suite: List[Dict] = []

    # 1. Directed chain n = 4 (max diameter 3)
    n = 4
    adj = [[1 if j == i + 1 else 0 for j in range(n)] for i in range(n)]
    suite.append({"name": "chain_n4", "n": n, "adj": adj, "s": 0, "t": 3, "category": "dag_chain"})

    # 2. Directed cycle n = 5
    n = 5
    adj = [[1 if j == (i + 1) % n else 0 for j in range(n)] for i in range(n)]
    suite.append({"name": "cycle_n5", "n": n, "adj": adj, "s": 0, "t": 4, "category": "cycle"})

    # 3. p-path diamond p=3, k=1 (n = 5)
    adj, s, t = build_p_path_diamond(3, 1)
    suite.append({"name": "diamond_p3_k1_n5", "n": len(adj), "adj": adj, "s": s, "t": t, "category": "diamond", "fail_mod": 3})

    # 4. Disconnected components n = 6
    n = 6
    adj = [[0] * n for _ in range(n)]
    adj[0][1] = adj[1][2] = adj[2][0] = 1
    adj[3][4] = adj[4][5] = 1
    suite.append({"name": "disconnected_n6", "n": n, "adj": adj, "s": 0, "t": 5, "category": "disconnected"})

    # 5. Two SCCs with one-way bridge n = 6
    n = 6
    adj = [[0] * n for _ in range(n)]
    adj[0][1] = adj[1][2] = adj[2][0] = 1
    adj[2][3] = 1
    adj[3][4] = adj[4][5] = adj[5][3] = 1
    suite.append({"name": "two_scc_bridge_n6", "n": n, "adj": adj, "s": 0, "t": 5, "category": "scc_bridge"})

    # 6. p-path diamond p=5, k=1 (n = 7)
    adj, s, t = build_p_path_diamond(5, 1)
    suite.append({"name": "diamond_p5_k1_n7", "n": len(adj), "adj": adj, "s": s, "t": t, "category": "diamond", "fail_mod": 5})

    # 7. p-path diamond p=3, k=2 (n = 8)
    adj, s, t = build_p_path_diamond(3, 2)
    suite.append({"name": "diamond_p3_k2_n8", "n": len(adj), "adj": adj, "s": s, "t": t, "category": "diamond", "fail_mod": 3})

    # 8. Dense deterministic random graph n = 8
    rng = random.Random(13008)
    n = 8
    adj = [[1 if (i != j and rng.random() < 0.45) else 0 for j in range(n)] for i in range(n)]
    suite.append({"name": "dense_rand_n8", "n": n, "adj": adj, "s": 0, "t": 7, "category": "dense"})

    # 9. p-path diamond p=7, k=1 (n = 9)
    adj, s, t = build_p_path_diamond(7, 1)
    suite.append({"name": "diamond_p7_k1_n9", "n": len(adj), "adj": adj, "s": s, "t": t, "category": "diamond", "fail_mod": 7})

    # 10. Two-stage multi-prime diamond (p1=3, p2=5, n = 10)
    adj, s, t = build_two_stage_diamond(3, 5)
    suite.append({"name": "multi_diamond_3x5_n10", "n": len(adj), "adj": adj, "s": s, "t": t, "category": "multi_diamond", "fail_mods": [3, 5]})

    # 11. Sparse transitive stress graph n = 12 (long chain + back edge + isolated sink)
    rng = random.Random(13012)
    n = 12
    adj = [[0] * n for _ in range(n)]
    for i in range(9):
        adj[i][i + 1] = 1
    adj[4][2] = 1
    adj[7][5] = 1
    adj[10][11] = 1
    suite.append({"name": "transitive_stress_n12", "n": n, "adj": adj, "s": 0, "t": 9, "category": "stress"})

    # 12. Dense + cycle + tail graph n = 16 (full 16-vertex stress test)
    rng = random.Random(13016)
    n = 16
    adj = [[0] * n for _ in range(n)]
    # Component A (0..11): long chain with sparse random chords
    for i in range(11):
        adj[i][i + 1] = 1
    for i in range(12):
        for j in range(12):
            if i != j and rng.random() < 0.15:
                adj[i][j] = 1
    # Component B (12..15): small cycle disconnected from A
    adj[12][13] = adj[13][14] = adj[14][15] = adj[15][12] = 1
    suite.append({"name": "mixed_stress_n16", "n": n, "adj": adj, "s": 0, "t": 11, "category": "stress_n16"})

    # 13. Full 16-vertex directed path (diameter 15 = n-1!)
    n = 16
    adj = [[1 if j == i + 1 else 0 for j in range(n)] for i in range(n)]
    suite.append({"name": "chain_n16", "n": n, "adj": adj, "s": 0, "t": 15, "category": "dag_chain_n16"})

    # Attach exact ground truth and edge count
    for g in suite:
        g["m"] = sum(sum(row) for row in g["adj"])
        g["truth_tc"] = floyd_warshall_reachability(g["adj"])
        g["truth_st"] = g["truth_tc"][g["s"]][g["t"]]
    return suite


# ---------------------------------------------------------------------------
# Strict Catalytic RAM Simulator
# ---------------------------------------------------------------------------

@dataclass
class CatalyticRAM:
    """
    Explicit word-addressed Catalytic RAM simulator.
    Every memory cell starts with arbitrary dirty data (random or adversarial)
    and MUST be restored bit-for-bit identically when the algorithm finishes.
    """
    mem: List[int] = field(default_factory=list)
    word_moduli: List[int] = field(default_factory=list)
    reads: int = 0
    writes: int = 0
    add_pow_calls: int = 0
    base_add_pow_calls: int = 0
    matmul_calls: int = 0

    def alloc(self, count: int, modulus: int, rng: random.Random, mode: str = "random") -> int:
        base = len(self.mem)
        for i in range(count):
            if mode == "random":
                v = rng.randrange(modulus)
            elif mode == "all_zero":
                v = 0
            elif mode == "all_max":
                v = modulus - 1
            elif mode == "alternating":
                v = (modulus - 1) if (i % 2 == 1) else 0
            elif mode == "adversarial_high":
                # Place values in the top invalid tail to stress strided-shift validation
                v = modulus - 1 - (i % max(1, min(7, modulus)))
            else:
                v = rng.randrange(modulus)
            self.mem.append(v)
            self.word_moduli.append(modulus)
        return base

    def read(self, addr: int) -> int:
        self.reads += 1
        return self.mem[addr]

    def write(self, addr: int, val: int) -> None:
        self.writes += 1
        m = self.word_moduli[addr]
        self.mem[addr] = val % m

    def add_mod(self, addr: int, delta: int) -> None:
        self.reads += 1
        self.writes += 1
        m = self.word_moduli[addr]
        self.mem[addr] = (self.mem[addr] + delta) % m

    def snapshot(self) -> List[int]:
        return self.mem[:]

    def assert_restored(self, snap: List[int], label: str = "") -> None:
        if len(self.mem) != len(snap):
            raise AssertionError(f"[{label}] Memory size changed: {len(snap)} -> {len(self.mem)}")
        for idx, (a, b) in enumerate(zip(snap, self.mem)):
            if a != b:
                raise AssertionError(
                    f"[{label}] Catalytic restoration FAILED at addr {idx}: before={a}, after={b}"
                )

    def total_bits(self) -> int:
        return sum(max(1, (m - 1).bit_length()) for m in self.word_moduli)


# ---------------------------------------------------------------------------
# Deterministic Binary-Search Strided-Shift Register Validation Lemma
# ---------------------------------------------------------------------------

def unique_bad_shift(tau: int, q: int, ell: int, q_max: int, n_reg: int) -> Optional[int]:
    """
    For an ell-bit register with initial dirty value tau in [0, 2^ell),
    modulus q <= q_max, and 2^ell >= (n_reg + 1) * q_max:
    Return the UNIQUE s in [0, n_reg] such that (tau + s * q_max) mod 2^ell >= q * floor(2^ell / q),
    or None if no such s exists. Runs in O(1) arithmetic operations.
    """
    two_ell = 1 << ell
    limit = q * (two_ell // q)
    if limit == two_ell:
        return None  # q divides 2^ell -> all values valid
    if tau >= limit:
        return 0
    # tau < limit: first s >= 1 with tau + s * q_max >= limit
    gap = limit - tau
    s = (gap + q_max - 1) // q_max
    if s <= n_reg:
        val = (tau + s * q_max) % two_ell
        if val >= limit:
            return s
    return None


def find_valid_strided_shift(
    ram: CatalyticRAM,
    addrs_and_moduli: Sequence[Tuple[int, int]],
    ell: int,
    q_max: int,
) -> Tuple[int, int]:
    """
    Deterministic O(N log N)-time, O(log N)-clean-space binary search finding s* in [0, N]
    such that shifting EVERY register r by + s* * q_max (mod 2^ell) makes it valid for its q_r.
    Returns (s_star, num_scans).
    """
    n_reg = len(addrs_and_moduli)
    two_ell = 1 << ell
    assert two_ell >= (n_reg + 1) * q_max, "Require 2^ell >= (N + 1) * q_max"
    lo = 0
    hi = n_reg + 1  # invariant: count of bad registers with s in [lo, hi) < hi - lo
    scans = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        cnt_l = 0
        cnt_r = 0
        scans += 1
        for addr, q in addrs_and_moduli:
            tau = ram.read(addr)
            sb = unique_bad_shift(tau, q, ell, q_max, n_reg)
            if sb is not None:
                if lo <= sb < mid:
                    cnt_l += 1
                elif mid <= sb < hi:
                    cnt_r += 1
        if cnt_l < (mid - lo):
            hi = mid
        else:
            assert cnt_r < (hi - mid), "Pigeonhole invariant violated!"
            lo = mid
    return lo, scans


def valid_reg_get_mod(ram: CatalyticRAM, addr: int, q: int) -> int:
    return ram.read(addr) % q


def valid_reg_add_mod(ram: CatalyticRAM, addr: int, delta: int, q: int, ell: int) -> None:
    """
    Valid-register modular addition: decompose R = a*q + b (with a*q + b < q*d),
    keep quotient a fixed and update b <- (b + delta) mod q.
    """
    two_ell = 1 << ell
    limit = q * (two_ell // q)
    val = ram.read(addr)
    assert val < limit, f"Register at addr {addr} invalid (val={val} >= limit={limit})"
    quot, rem = divmod(val, q)
    new_rem = (rem + delta) % q
    ram.write(addr, quot * q + new_rem)


# ---------------------------------------------------------------------------
# Helper: Clean Catalytic Matrix Powering AddMatPow(R_out, W, r, scale, mod)
# ---------------------------------------------------------------------------

def catalytic_add_mat_pow_mod(
    ram: CatalyticRAM,
    r_out_base: int,
    w_base: int,
    n: int,
    r: int,
    scale: int,
    mod: int,
) -> None:
    """
    Cleanly performs R_out[i, j] += scale * (W^r)[i, j] (mod mod) where W is
    materialized in catalytic memory at w_base.
    In our RAM simulator, we compute W^r using standard repeated squaring
    (which in the theoretical model is executed via arXiv:2610.24377 Thm 4.3 + Cor 4.11
    in O(r^{log_2 3} n^{omega+o(1)}) time and O(log n) clean space, cleanly restoring
    its scratch registers).
    """
    if scale % mod == 0:
        return
    W = [[ram.read(w_base + i * n + j) for j in range(n)] for i in range(n)]
    # Count binary-powering matrix multiplications
    ram.matmul_calls += max(1, r.bit_length() - 1 + bin(r).count("1") - 1)
    Wr = mat_pow_mod(W, r, mod)
    for i in range(n):
        for j in range(n):
            ram.add_mod(r_out_base + i * n + j, scale * Wr[i][j])


def catalytic_add_mat_pow_valid(
    ram: CatalyticRAM,
    r_out_base: int,
    w_base: int,
    n: int,
    r: int,
    scale: int,
    q: int,
    ell: int,
) -> None:
    """Same as catalytic_add_mat_pow_mod, operating on valid ell-bit registers mod q."""
    if scale % q == 0:
        return
    W = [[valid_reg_get_mod(ram, w_base + i * n + j, q) for j in range(n)] for i in range(n)]
    ram.matmul_calls += max(1, r.bit_length() - 1 + bin(r).count("1") - 1)
    Wr = mat_pow_mod(W, r, q)
    for i in range(n):
        for j in range(n):
            valid_reg_add_mod(ram, r_out_base + i * n + j, scale * Wr[i][j], q, ell)


# ---------------------------------------------------------------------------
# Algorithm A0: Standalone 8-Step Indirect-Address Boolean FiniteDiff
# Branching factor: 4(r + 1) calls per level
# ---------------------------------------------------------------------------

def run_algorithm_a0_standalone_8step(
    adj: List[List[int]],
    r: int = 2,
    use_pow2_modulus: bool = False,
    dirty_mode: str = "random",
    seed: int = 100,
) -> Dict:
    """
    Standalone 8-step indirect-address zero-test composed with r-ary FiniteDiff.
    - If use_pow2_modulus=False: single prime p > max(r, n^{r-1}), dividing by r! mod p.
    - If use_pow2_modulus=True: exact power of 2 M = 2^b > 2^{v_2(r!)} * n^{r-1}
      (dividing by odd_part(r!) mod 2^b, keeping 2^{v_2(r!)} inside X without loss!).
    Exact call count per level:
      - Step W += B for k = 1..r: r calls to 8-step gadget (4r calls to AddPow(t-1))
      - Cleanup W -= r * B: 1 call to 8-step gadget with c = -r (4 calls to AddPow(t-1))
      -> Total = 4(r + 1) calls to AddPow(t-1) per level!
    """
    n = len(adj)
    B0 = i_plus_a(adj)
    h = 1
    while r ** h < n:
        h += 1

    if use_pow2_modulus:
        v2 = v2_factorial(r)
        odd_inv = modinv(odd_part_factorial(r), 1 << (v2 + (r - 1) * max(1, (n - 1).bit_length()) + 4))
        mod = next_pow2_gt((1 << v2) * (n ** (r - 1)))
        odd_inv = modinv(odd_part_factorial(r), mod)
        base_scale = 1 << v2  # X_0 = 2^{v2} * B0^r so all levels satisfy X_t = 2^{v2} * B_t^r
    else:
        mod = next_prime(max(r, n ** (r - 1)) + 1)
        odd_inv = modinv(math.factorial(r), mod)
        base_scale = 1

    rng = random.Random(seed)
    ram = CatalyticRAM()

    # Allocate per-level dirty memory: W_t (n^2), tau_t (n^2), H_t (n^2 * mod)
    W_bases: List[int] = []
    tau_bases: List[int] = []
    H_bases: List[int] = []
    for _ in range(h):
        W_bases.append(ram.alloc(n * n, mod, rng, dirty_mode))
        tau_bases.append(ram.alloc(n * n, mod, rng, dirty_mode))
        H_bases.append(ram.alloc(n * n * mod, mod, rng, dirty_mode))
    # Top-level output register R_top (n^2)
    R_top = ram.alloc(n * n, mod, rng, dirty_mode)
    R_top_init = [ram.mem[R_top + idx] for idx in range(n * n)]

    snap_all = ram.snapshot()
    B0_r = mat_pow_mod(B0, r, mod)

    def add_pow(level: int, target_base: int, s: int) -> None:
        ram.add_pow_calls += 1
        if level == 0:
            ram.base_add_pow_calls += 1
            ram.matmul_calls += max(1, r.bit_length() - 1 + bin(r).count("1") - 1)
            for i in range(n):
                for j in range(n):
                    ram.add_mod(target_base + i * n + j, s * base_scale * B0_r[i][j])
            return

        W_b = W_bases[level - 1]
        tau_b = tau_bases[level - 1]
        H_b = H_bases[level - 1]

        def gadget_8step_add(out_b: int, c: int) -> None:
            # 1. R_out -= H[tau]
            for idx in range(n * n):
                tval = ram.read(tau_b + idx)
                ram.add_mod(out_b + idx, -ram.read(H_b + idx * mod + tval))
            # 2. AddPow(level - 1, tau, +1) [Call 1]
            add_pow(level - 1, tau_b, +1)
            # 3. H[tau] -= c
            for idx in range(n * n):
                tval = ram.read(tau_b + idx)
                ram.add_mod(H_b + idx * mod + tval, -c)
            # 4. AddPow(level - 1, tau, -1) [Call 2]
            add_pow(level - 1, tau_b, -1)
            # 5. R_out += H[tau] + c
            for idx in range(n * n):
                tval = ram.read(tau_b + idx)
                ram.add_mod(out_b + idx, ram.read(H_b + idx * mod + tval) + c)
            # 6. AddPow(level - 1, tau, +1) [Call 3]
            add_pow(level - 1, tau_b, +1)
            # 7. H[tau] += c (restores H)
            for idx in range(n * n):
                tval = ram.read(tau_b + idx)
                ram.add_mod(H_b + idx * mod + tval, +c)
            # 8. AddPow(level - 1, tau, -1) [Call 4]
            add_pow(level - 1, tau_b, -1)

        # k = 0: accumulate alpha_0 * W_0^r
        sign0 = -1 if (r % 2 == 1) else 1
        alpha0 = (s * odd_inv * sign0 * math.comb(r, 0)) % mod
        catalytic_add_mat_pow_mod(ram, target_base, W_b, n, r, alpha0, mod)

        # k = 1 .. r: step W += B via standalone 8-step gadget, evaluate W^r
        for k in range(1, r + 1):
            gadget_8step_add(W_b, +1)
            sign_k = -1 if ((r - k) % 2 == 1) else 1
            alpha_k = (s * odd_inv * sign_k * math.comb(r, k)) % mod
            catalytic_add_mat_pow_mod(ram, target_base, W_b, n, r, alpha_k, mod)

        # Restore W via one standalone 8-step gadget with c = -r
        gadget_8step_add(W_b, -r)

    # Top-level Boolean thresholding into R_top using level h - 1 (4 calls to add_pow(h-1))
    tau_top = tau_bases[h - 1]
    H_top = H_bases[h - 1]
    for idx in range(n * n):
        tval = ram.read(tau_top + idx)
        ram.add_mod(R_top + idx, -ram.read(H_top + idx * mod + tval))
    add_pow(h - 1, tau_top, +1)
    for idx in range(n * n):
        tval = ram.read(tau_top + idx)
        ram.add_mod(H_top + idx * mod + tval, -1)
    add_pow(h - 1, tau_top, -1)
    for idx in range(n * n):
        tval = ram.read(tau_top + idx)
        ram.add_mod(R_top + idx, ram.read(H_top + idx * mod + tval) + 1)
    add_pow(h - 1, tau_top, +1)
    for idx in range(n * n):
        tval = ram.read(tau_top + idx)
        ram.add_mod(H_top + idx * mod + tval, +1)
    add_pow(h - 1, tau_top, -1)

    # Extract All-Pairs Transitive Closure from R_top - R_top_init
    tc = [[(ram.read(R_top + i * n + j) - R_top_init[i * n + j]) % mod for j in range(n)] for i in range(n)]

    # Uncompute R_top to verify complete global catalytic restoration
    for idx in range(n * n):
        ram.add_mod(R_top + idx, -tc[idx // n][idx % n])
    ram.assert_restored(snap_all, f"A0(r={r},pow2={use_pow2_modulus})")

    expected_base_calls = 4 * ((4 * (r + 1)) ** (h - 1))
    assert ram.base_add_pow_calls == expected_base_calls, (
        f"A0 base call count mismatch: got {ram.base_add_pow_calls}, expected {expected_base_calls}"
    )

    return {
        "algorithm": "A0_standalone_8step_pow2" if use_pow2_modulus else "A0_standalone_8step_prime",
        "n": n,
        "r": r,
        "h": h,
        "modulus": mod,
        "tc": tc,
        "base_add_pow_calls": ram.base_add_pow_calls,
        "expected_base_calls": expected_base_calls,
        "total_add_pow_calls": ram.add_pow_calls,
        "matmul_calls": ram.matmul_calls,
        "ram_reads": ram.reads,
        "ram_writes": ram.writes,
        "cat_words": len(ram.mem),
        "cat_bits": ram.total_bits(),
        "restored_exact": True,
    }


# ---------------------------------------------------------------------------
# Algorithm A1: Fused Telescoping 2(r+1)-Call Indirect-Address Boolean FiniteDiff
# (Coordinator #117 Upgrade -- both prime Z_p and exact power-of-2 Z_{2^b})
# ---------------------------------------------------------------------------

def run_algorithm_a1_telescoping(
    adj: List[List[int]],
    r: int = 2,
    use_pow2_modulus: bool = True,
    dirty_mode: str = "random",
    seed: int = 200,
) -> Dict:
    """
    Fused Telescoping 2(r+1)-Call Indirect-Address Boolean FiniteDiff.
    Cuts the branching factor per level IN HALF from 4(r+1) down to 2(r+1)!
    - For k = 1..r: 2 calls to AddPow(t-1), leaving H[tau_0 + X] = H_0[tau_0 + X] - k
      and stepping W from W_0 + (k-1)B to W_0 + kB.
    - Simultaneous cleanup: 2 calls to AddPow(t-1) adding +r to H[tau_0 + X]
      while restoring BOTH H and W identically!
    Works both over prime Z_p (p > max(r, n^{r-1})) and over exact power-of-2
    Z_{2^b} (2^b > 2^{v_2(r!)} * n^{r-1}) with ZERO non-power-of-2 encoding!
    """
    n = len(adj)
    B0 = i_plus_a(adj)
    h = 1
    while r ** h < n:
        h += 1

    if use_pow2_modulus:
        v2 = v2_factorial(r)
        mod = next_pow2_gt((1 << v2) * (n ** (r - 1)))
        odd_inv = modinv(odd_part_factorial(r), mod)
        base_scale = 1 << v2
    else:
        mod = next_prime(max(r, n ** (r - 1)) + 1)
        odd_inv = modinv(math.factorial(r), mod)
        base_scale = 1

    rng = random.Random(seed)
    ram = CatalyticRAM()

    W_bases: List[int] = []
    tau_bases: List[int] = []
    H_bases: List[int] = []
    for _ in range(h):
        W_bases.append(ram.alloc(n * n, mod, rng, dirty_mode))
        tau_bases.append(ram.alloc(n * n, mod, rng, dirty_mode))
        H_bases.append(ram.alloc(n * n * mod, mod, rng, dirty_mode))
    R_top = ram.alloc(n * n, mod, rng, dirty_mode)
    R_top_init = [ram.mem[R_top + idx] for idx in range(n * n)]

    snap_all = ram.snapshot()
    B0_r = mat_pow_mod(B0, r, mod)

    def add_pow(level: int, target_base: int, s: int) -> None:
        ram.add_pow_calls += 1
        if level == 0:
            ram.base_add_pow_calls += 1
            ram.matmul_calls += max(1, r.bit_length() - 1 + bin(r).count("1") - 1)
            for i in range(n):
                for j in range(n):
                    ram.add_mod(target_base + i * n + j, s * base_scale * B0_r[i][j])
            return

        W_b = W_bases[level - 1]
        tau_b = tau_bases[level - 1]
        H_b = H_bases[level - 1]

        # k = 0 (0 calls to level - 1)
        sign0 = -1 if (r % 2 == 1) else 1
        alpha0 = (s * odd_inv * sign0 * math.comb(r, 0)) % mod
        catalytic_add_mat_pow_mod(ram, target_base, W_b, n, r, alpha0, mod)

        # k = 1 .. r (2 calls to level - 1 per k)
        for k in range(1, r + 1):
            for idx in range(n * n):
                tval = ram.read(tau_b + idx)
                ram.add_mod(W_b + idx, -ram.read(H_b + idx * mod + tval))
            add_pow(level - 1, tau_b, +1)  # Call 2k - 1
            for idx in range(n * n):
                tval = ram.read(tau_b + idx)
                ram.add_mod(H_b + idx * mod + tval, -1)
            add_pow(level - 1, tau_b, -1)  # Call 2k
            for idx in range(n * n):
                tval = ram.read(tau_b + idx)
                ram.add_mod(W_b + idx, ram.read(H_b + idx * mod + tval) + 1)

            sign_k = -1 if ((r - k) % 2 == 1) else 1
            alpha_k = (s * odd_inv * sign_k * math.comb(r, k)) % mod
            catalytic_add_mat_pow_mod(ram, target_base, W_b, n, r, alpha_k, mod)

        # Simultaneous Cleanup (2 calls to level - 1 total: restores H, tau, and W!)
        for idx in range(n * n):
            tval = ram.read(tau_b + idx)
            ram.add_mod(W_b + idx, -ram.read(H_b + idx * mod + tval))
        add_pow(level - 1, tau_b, +1)  # Call 2r + 1
        for idx in range(n * n):
            tval = ram.read(tau_b + idx)
            ram.add_mod(H_b + idx * mod + tval, +r)
        add_pow(level - 1, tau_b, -1)  # Call 2r + 2
        for idx in range(n * n):
            tval = ram.read(tau_b + idx)
            ram.add_mod(W_b + idx, ram.read(H_b + idx * mod + tval) - r)

    # Top-level Boolean thresholding into R_top (2-pass / 8-step clean restore = 4 calls to h-1)
    tau_top = tau_bases[h - 1]
    H_top = H_bases[h - 1]
    for idx in range(n * n):
        tval = ram.read(tau_top + idx)
        ram.add_mod(R_top + idx, -ram.read(H_top + idx * mod + tval))
    add_pow(h - 1, tau_top, +1)
    for idx in range(n * n):
        tval = ram.read(tau_top + idx)
        ram.add_mod(H_top + idx * mod + tval, -1)
    add_pow(h - 1, tau_top, -1)
    for idx in range(n * n):
        tval = ram.read(tau_top + idx)
        ram.add_mod(R_top + idx, ram.read(H_top + idx * mod + tval) + 1)
    # Read All-Pairs TC in 2-pass style before restoring H_top via 2 more calls
    tc = [[(ram.read(R_top + i * n + j) - R_top_init[i * n + j]) % mod for j in range(n)] for i in range(n)]
    # Restore H_top and R_top cleanly
    add_pow(h - 1, tau_top, +1)
    for idx in range(n * n):
        tval = ram.read(tau_top + idx)
        ram.add_mod(H_top + idx * mod + tval, +1)
    add_pow(h - 1, tau_top, -1)
    for idx in range(n * n):
        ram.add_mod(R_top + idx, -tc[idx // n][idx % n])

    ram.assert_restored(snap_all, f"A1(r={r},pow2={use_pow2_modulus})")

    expected_base_calls = 4 * ((2 * (r + 1)) ** (h - 1))
    assert ram.base_add_pow_calls == expected_base_calls, (
        f"A1 base call count mismatch: got {ram.base_add_pow_calls}, expected {expected_base_calls}"
    )

    return {
        "algorithm": "A1_telescoping_pow2" if use_pow2_modulus else "A1_telescoping_prime",
        "n": n,
        "r": r,
        "h": h,
        "modulus": mod,
        "tc": tc,
        "base_add_pow_calls": ram.base_add_pow_calls,
        "expected_base_calls": expected_base_calls,
        "total_add_pow_calls": ram.add_pow_calls,
        "matmul_calls": ram.matmul_calls,
        "ram_reads": ram.reads,
        "ram_writes": ram.writes,
        "cat_words": len(ram.mem),
        "cat_bits": ram.total_bits(),
        "restored_exact": True,
    }


# ---------------------------------------------------------------------------
# Algorithm A2: Non-Restoring 5-Step + Binary Squaring Tree (2r calls/level)
# Works directly over exact power-of-2 Z_{2^b} for r = 2^k (zero FiniteDiff!)
# ---------------------------------------------------------------------------

def run_algorithm_a2_binary_squaring_2r(
    adj: List[List[int]],
    r: int = 2,
    dirty_mode: str = "random",
    seed: int = 300,
) -> Dict:
    """
    2r-call Non-Restoring 5-Step Thresholding + Binary Squaring Tree over Z_{2^b}.
    Requires r = 2^k (power of 2) and 2^b > n^{r-1}.
    Uses arXiv:2610.24377 Thm 4.3's 2-call transparent squaring chain (r calls to A_{t-1})
    composed with non-restoring 5-step thresholding (2 calls to P_t) -> EXACTLY 2r calls
    to A_{t-1} per level!
    Note: Forward A_t adds B_t into R_t (leaving private helper tables shifted reversibly);
    running exact inverse A_t^{-1} restores ALL registers at ALL levels bit-for-bit!
    """
    assert r >= 2 and (r & (r - 1)) == 0, "A2 requires r to be a power of 2"
    k_pow = r.bit_length() - 1
    n = len(adj)
    B0 = i_plus_a(adj)
    h = 1
    while r ** h < n:
        h += 1
    mod = next_pow2_gt(n ** (r - 1))

    rng = random.Random(seed)
    ram = CatalyticRAM()

    # For each level t in 0..h: R_t holds the level-t matrix (n^2 words)
    R_bases = [ram.alloc(n * n, mod, rng, dirty_mode) for _ in range(h + 1)]
    # For each level t in 1..h:
    #   - Squaring chain layers s in 1..k_pow:
    #       Q_{t,s} (output of layer s, n^2 words), C1_{t,s} (n^2), C2_{t,s} (n^2)
    #   - Thresholding table H_t (n^2 * mod words)
    Q_bases: List[List[int]] = [[]]
    C1_bases: List[List[int]] = [[]]
    C2_bases: List[List[int]] = [[]]
    H_bases: List[int] = [-1]
    for _ in range(1, h + 1):
        qs = [ram.alloc(n * n, mod, rng, dirty_mode) for _ in range(k_pow)]
        c1s = [ram.alloc(n * n, mod, rng, dirty_mode) for _ in range(k_pow)]
        c2s = [ram.alloc(n * n, mod, rng, dirty_mode) for _ in range(k_pow)]
        Q_bases.append(qs)
        C1_bases.append(c1s)
        C2_bases.append(c2s)
        H_bases.append(ram.alloc(n * n * mod, mod, rng, dirty_mode))

    snap_all = ram.snapshot()
    R_top_init = [ram.mem[R_bases[h] + idx] for idx in range(n * n)]

    def read_mat(base: int) -> List[List[int]]:
        return [[ram.read(base + i * n + j) for j in range(n)] for i in range(n)]

    def add_mat(base: int, M: List[List[int]], sign: int = 1) -> None:
        for i in range(n):
            for j in range(n):
                ram.add_mod(base + i * n + j, sign * M[i][j])

    def transparent_square_fwd(in_base: int, out_base: int, c1_base: int, c2_base: int, sub_fwd, sub_rev) -> None:
        """
        arXiv:2610.24377 Thm 4.3 2-call transparent matrix squaring:
        If sub_fwd maps M_in -> M_in + X (and sub_rev restores it),
        then this maps out -> out + X^2 (mod mod), leaving c1, c2 reversibly shifted!
        Algebra:
          1. out += M_in*M_in + M_in*C1 + C2*M_in
          2. sub_fwd()   [M_in = A + X]
          3. out += M_in*M_in; C1 += M_in; C2 += M_in
          4. sub_rev()   [M_in = A]
          5. out -= M_in*C1 + C2*M_in
        Check:
          (A^2 + A*C1 + C2*A) + (A+X)^2 - A*(C1+A+X) - (C2+A+X)*A = X^2!
        """
        A = read_mat(in_base)
        C1 = read_mat(c1_base)
        C2 = read_mat(c2_base)
        ram.matmul_calls += 3
        add_mat(out_base, mat_mul_mod(A, A, mod), +1)
        add_mat(out_base, mat_mul_mod(A, C1, mod), +1)
        add_mat(out_base, mat_mul_mod(C2, A, mod), +1)

        sub_fwd()

        AX = read_mat(in_base)
        ram.matmul_calls += 1
        add_mat(out_base, mat_mul_mod(AX, AX, mod), +1)
        add_mat(c1_base, AX, +1)
        add_mat(c2_base, AX, +1)

        sub_rev()

        A2 = read_mat(in_base)
        C1p = read_mat(c1_base)
        C2p = read_mat(c2_base)
        ram.matmul_calls += 2
        add_mat(out_base, mat_mul_mod(A2, C1p, mod), -1)
        add_mat(out_base, mat_mul_mod(C2p, A2, mod), -1)

    def transparent_square_rev(in_base: int, out_base: int, c1_base: int, c2_base: int, sub_fwd, sub_rev) -> None:
        """Exact step-by-step reverse of transparent_square_fwd!"""
        A2 = read_mat(in_base)
        C1p = read_mat(c1_base)
        C2p = read_mat(c2_base)
        ram.matmul_calls += 2
        add_mat(out_base, mat_mul_mod(C2p, A2, mod), +1)
        add_mat(out_base, mat_mul_mod(A2, C1p, mod), +1)

        sub_fwd()

        AX = read_mat(in_base)
        ram.matmul_calls += 1
        add_mat(c2_base, AX, -1)
        add_mat(c1_base, AX, -1)
        add_mat(out_base, mat_mul_mod(AX, AX, mod), -1)

        sub_rev()

        A = read_mat(in_base)
        C1 = read_mat(c1_base)
        C2 = read_mat(c2_base)
        ram.matmul_calls += 3
        add_mat(out_base, mat_mul_mod(C2, A, mod), -1)
        add_mat(out_base, mat_mul_mod(A, C1, mod), -1)
        add_mat(out_base, mat_mul_mod(A, A, mod), -1)

    def level_fwd(level: int) -> None:
        ram.add_pow_calls += 1
        if level == 0:
            ram.base_add_pow_calls += 1
            add_mat(R_bases[0], B0, +1)
            return

        # Build recursive squaring chain P_{level, s}: adds (B_{level-1})^{2^s} into Q[level][s-1]
        def sq_fwd(s: int) -> None:
            if s == 0:
                level_fwd(level - 1)
                return
            in_b = R_bases[level - 1] if s == 1 else Q_bases[level][s - 2]
            out_b = Q_bases[level][s - 1]
            c1_b = C1_bases[level][s - 1]
            c2_b = C2_bases[level][s - 1]
            transparent_square_fwd(in_b, out_b, c1_b, c2_b, lambda: sq_fwd(s - 1), lambda: sq_rev(s - 1))

        def sq_rev(s: int) -> None:
            if s == 0:
                level_rev(level - 1)
                return
            in_b = R_bases[level - 1] if s == 1 else Q_bases[level][s - 2]
            out_b = Q_bases[level][s - 1]
            c1_b = C1_bases[level][s - 1]
            c2_b = C2_bases[level][s - 1]
            transparent_square_rev(in_b, out_b, c1_b, c2_b, lambda: sq_fwd(s - 1), lambda: sq_rev(s - 1))

        tau_b = Q_bases[level][k_pow - 1]
        H_b = H_bases[level]
        R_b = R_bases[level]

        # 5-step non-restoring Boolean thresholding (2 calls to sq_fwd/sq_rev -> 2r calls to level-1!)
        for idx in range(n * n):
            tval = ram.read(tau_b + idx)
            ram.add_mod(R_b + idx, -ram.read(H_b + idx * mod + tval))
        sq_fwd(k_pow)
        for idx in range(n * n):
            tval = ram.read(tau_b + idx)
            ram.add_mod(H_b + idx * mod + tval, -1)
        sq_rev(k_pow)
        for idx in range(n * n):
            tval = ram.read(tau_b + idx)
            ram.add_mod(R_b + idx, ram.read(H_b + idx * mod + tval) + 1)

    def level_rev(level: int) -> None:
        ram.add_pow_calls += 1
        if level == 0:
            ram.base_add_pow_calls += 1
            add_mat(R_bases[0], B0, -1)
            return

        def sq_fwd(s: int) -> None:
            if s == 0:
                level_fwd(level - 1)
                return
            in_b = R_bases[level - 1] if s == 1 else Q_bases[level][s - 2]
            out_b = Q_bases[level][s - 1]
            c1_b = C1_bases[level][s - 1]
            c2_b = C2_bases[level][s - 1]
            transparent_square_fwd(in_b, out_b, c1_b, c2_b, lambda: sq_fwd(s - 1), lambda: sq_rev(s - 1))

        def sq_rev(s: int) -> None:
            if s == 0:
                level_rev(level - 1)
                return
            in_b = R_bases[level - 1] if s == 1 else Q_bases[level][s - 2]
            out_b = Q_bases[level][s - 1]
            c1_b = C1_bases[level][s - 1]
            c2_b = C2_bases[level][s - 1]
            transparent_square_rev(in_b, out_b, c1_b, c2_b, lambda: sq_fwd(s - 1), lambda: sq_rev(s - 1))

        tau_b = Q_bases[level][k_pow - 1]
        H_b = H_bases[level]
        R_b = R_bases[level]

        # Exact step-by-step reverse of 5-step thresholding (restores R_b, H_b, tau_b, Q, C1, C2!)
        for idx in range(n * n):
            tval = ram.read(tau_b + idx)
            ram.add_mod(R_b + idx, -(ram.read(H_b + idx * mod + tval) + 1))
        sq_fwd(k_pow)
        for idx in range(n * n):
            tval = ram.read(tau_b + idx)
            ram.add_mod(H_b + idx * mod + tval, +1)
        sq_rev(k_pow)
        for idx in range(n * n):
            tval = ram.read(tau_b + idx)
            ram.add_mod(R_b + idx, +ram.read(H_b + idx * mod + tval))

    # Forward pass -> R_bases[h] = R_top_init + B_h (mod mod)
    level_fwd(h)
    fwd_base_calls = ram.base_add_pow_calls
    tc = [[(ram.read(R_bases[h] + i * n + j) - R_top_init[i * n + j]) % mod for j in range(n)] for i in range(n)]
    # Reverse pass -> restores EVERY single word of catalytic RAM identically!
    level_rev(h)
    ram.assert_restored(snap_all, f"A2(r={r})")

    expected_fwd_base_calls = (2 * r) ** h
    assert fwd_base_calls == expected_fwd_base_calls, (
        f"A2 forward base calls mismatch: got {fwd_base_calls}, expected {expected_fwd_base_calls}"
    )
    assert ram.base_add_pow_calls == 2 * expected_fwd_base_calls

    return {
        "algorithm": "A2_binary_squaring_2r_pow2",
        "n": n,
        "r": r,
        "h": h,
        "modulus": mod,
        "tc": tc,
        "fwd_base_calls": fwd_base_calls,
        "expected_fwd_base_calls": expected_fwd_base_calls,
        "total_base_calls_with_uncompute": ram.base_add_pow_calls,
        "matmul_calls": ram.matmul_calls,
        "ram_reads": ram.reads,
        "ram_writes": ram.writes,
        "cat_words": len(ram.mem),
        "cat_bits": ram.total_bits(),
        "restored_exact": True,
    }


# ---------------------------------------------------------------------------
# Algorithm A3: 2-Stage CRT Telescoping 4(r+1)-Call over Raw Binary Words
# Achieves n^{omega+1+o(1)} time & n^{omega+o(1)} (or n^{2+o(1)}) catalytic space!
# Uses Deterministic Binary-Search Strided-Shift Register Validation!
# ---------------------------------------------------------------------------

def run_algorithm_a3_two_stage_crt(
    adj: List[List[int]],
    r: int = 2,
    dirty_mode: str = "adversarial_high",
    seed: int = 400,
) -> Dict:
    """
    2-Stage CRT Telescoping Boolean Matrix Powering over raw ell-bit binary registers.
    - Primes q_1, ..., q_k > r with prod(q_a) > n^{r-1}.
    - Table sizes:
        * H_t^{(a)}: n^2 * q_a words over Z_{M_sigma} (power of 2, ZERO preprocessing!)
        * sigma_t: n^2 words over Z_{M_sigma} (power of 2)
        * W_t^{(a)}, tau_t^{(a)}, G_t^{(a)}: raw ell-bit binary words validated
          deterministically via Binary-Search Strided-Shift Validation!
    - Branching factor per level: EXACTLY 4(r + 1) calls to AddPow_CRT(level - 1)!
    - Total catalytic table words per level: O(n^2 * (sum q_a + k * 2^{b_k})) = O~(r^2 n^2)
      (completely breaking the n^{r+1} single-table space barrier!).
    """
    n = len(adj)
    B0 = i_plus_a(adj)
    h = 1
    while r ** h < n:
        h += 1

    primes = primes_above_with_product_gt(r, n ** (r - 1))
    k_primes = len(primes)
    q_max = max(primes)
    m_sigma = next_pow2_gt(k_primes)  # exact power of 2 > k_primes

    # Count total non-power-of-2 registers across all levels to choose ell
    # Per level: W (k*n^2), tau (k*n^2), G (k*n^2*m_sigma)
    # Plus top output R_top (n^2 words mod 2, power of 2 -> no shift needed!)
    per_level_q_regs = k_primes * n * n * (2 + m_sigma)
    total_q_regs = h * per_level_q_regs
    two_ell = next_pow2_gt((total_q_regs + 1) * q_max - 1)
    ell = (two_ell - 1).bit_length()

    rng = random.Random(seed)
    ram = CatalyticRAM()

    # Allocate raw ell-bit binary registers for W, tau, G (validated via strided shift)
    W_bases: List[List[int]] = []
    tau_bases: List[List[int]] = []
    G_bases: List[List[int]] = []
    q_reg_specs: List[Tuple[int, int]] = []

    for _ in range(h):
        w_lv, tau_lv, g_lv = [], [], []
        for q in primes:
            wb = ram.alloc(n * n, two_ell, rng, dirty_mode)
            tb = ram.alloc(n * n, two_ell, rng, dirty_mode)
            gb = ram.alloc(n * n * m_sigma, two_ell, rng, dirty_mode)
            w_lv.append(wb)
            tau_lv.append(tb)
            g_lv.append(gb)
            for off in range(n * n):
                q_reg_specs.append((wb + off, q))
                q_reg_specs.append((tb + off, q))
            for off in range(n * n * m_sigma):
                q_reg_specs.append((gb + off, q))
        W_bases.append(w_lv)
        tau_bases.append(tau_lv)
        G_bases.append(g_lv)

    # Allocate exact power-of-2 registers for sigma_t, H_t^{(a)}, G_top, and R_top
    # (ZERO non-power-of-2 validation needed!)
    sigma_bases: List[int] = []
    H_bases: List[List[int]] = []
    for _ in range(h):
        sigma_bases.append(ram.alloc(n * n, m_sigma, rng, dirty_mode))
        h_lv = [ram.alloc(n * n * q, m_sigma, rng, dirty_mode) for q in primes]
        H_bases.append(h_lv)
    # Top-level mod-2 dirty zero-test table G_top (n^2 * m_sigma dirty bits, zero clean arrays!)
    G_top = ram.alloc(n * n * m_sigma, 2, rng, dirty_mode)
    R_top = ram.alloc(n * n, 2, rng, dirty_mode)
    # Harness-only snapshot to verify dirty-XOR output R_top_after == R_top_init XOR TC
    R_top_init = [ram.mem[R_top + idx] for idx in range(n * n)]

    snap_all = ram.snapshot()

    # Step 0: Deterministic Binary-Search Strided-Shift Validation
    s_star, shift_scans = find_valid_strided_shift(ram, q_reg_specs, ell, q_max)
    beta_star = (s_star * q_max) % two_ell
    for addr, _q in q_reg_specs:
        ram.add_mod(addr, beta_star)

    # Precompute base B0^r mod q_a and (r!)^{-1} mod q_a
    B0_r_mod_q = [mat_pow_mod(B0, r, q) for q in primes]
    rfact_inv = [modinv(math.factorial(r), q) for q in primes]

    def add_pow_crt(level: int, target_bases_q: List[int], s: int) -> None:
        ram.add_pow_calls += 1
        if level == 0:
            ram.base_add_pow_calls += 1
            ram.matmul_calls += k_primes * max(1, r.bit_length() - 1 + bin(r).count("1") - 1)
            for a, q in enumerate(primes):
                M = B0_r_mod_q[a]
                tb = target_bases_q[a]
                for i in range(n):
                    for j in range(n):
                        valid_reg_add_mod(ram, tb + i * n + j, s * M[i][j], q, ell)
            return

        W_lv = W_bases[level - 1]
        tau_lv = tau_bases[level - 1]
        G_lv = G_bases[level - 1]
        sig_b = sigma_bases[level - 1]
        H_lv = H_bases[level - 1]

        def popcount_fwd() -> None:
            # 5-step non-restoring PopCountStep (2 calls to level - 1)
            for a, q in enumerate(primes):
                tb = tau_lv[a]
                hb = H_lv[a]
                for idx in range(n * n):
                    tval = valid_reg_get_mod(ram, tb + idx, q)
                    ram.add_mod(sig_b + idx, -ram.read(hb + idx * q + tval))
            add_pow_crt(level - 1, tau_lv, +1)
            for a, q in enumerate(primes):
                tb = tau_lv[a]
                hb = H_lv[a]
                for idx in range(n * n):
                    tval = valid_reg_get_mod(ram, tb + idx, q)
                    ram.add_mod(hb + idx * q + tval, -1)
            add_pow_crt(level - 1, tau_lv, -1)
            for a, q in enumerate(primes):
                tb = tau_lv[a]
                hb = H_lv[a]
                for idx in range(n * n):
                    tval = valid_reg_get_mod(ram, tb + idx, q)
                    ram.add_mod(sig_b + idx, ram.read(hb + idx * q + tval) + 1)

        def popcount_rev() -> None:
            # Exact inverse of PopCountStep (2 calls to level - 1, restores sigma, H, tau!)
            for a, q in enumerate(primes):
                tb = tau_lv[a]
                hb = H_lv[a]
                for idx in range(n * n):
                    tval = valid_reg_get_mod(ram, tb + idx, q)
                    ram.add_mod(sig_b + idx, -(ram.read(hb + idx * q + tval) + 1))
            add_pow_crt(level - 1, tau_lv, +1)
            for a, q in enumerate(primes):
                tb = tau_lv[a]
                hb = H_lv[a]
                for idx in range(n * n):
                    tval = valid_reg_get_mod(ram, tb + idx, q)
                    ram.add_mod(hb + idx * q + tval, +1)
            add_pow_crt(level - 1, tau_lv, -1)
            for a, q in enumerate(primes):
                tb = tau_lv[a]
                hb = H_lv[a]
                for idx in range(n * n):
                    tval = valid_reg_get_mod(ram, tb + idx, q)
                    ram.add_mod(sig_b + idx, +ram.read(hb + idx * q + tval))

        # j = 0: accumulate alpha_{0, a} * W_0^r mod q_a
        sign0 = -1 if (r % 2 == 1) else 1
        for a, q in enumerate(primes):
            alpha0 = (s * rfact_inv[a] * sign0 * math.comb(r, 0)) % q
            catalytic_add_mat_pow_valid(ram, target_bases_q[a], W_lv[a], n, r, alpha0, q, ell)

        # j = 1 .. r: step all W^{(a)} += B_t simultaneously via outer telescoping + popcount!
        for j_fd in range(1, r + 1):
            for a, q in enumerate(primes):
                wb = W_lv[a]
                gb = G_lv[a]
                for idx in range(n * n):
                    sval = ram.read(sig_b + idx)
                    gval = valid_reg_get_mod(ram, gb + idx * m_sigma + sval, q)
                    valid_reg_add_mod(ram, wb + idx, -gval, q, ell)
            popcount_fwd()
            for a, q in enumerate(primes):
                gb = G_lv[a]
                for idx in range(n * n):
                    sval = ram.read(sig_b + idx)
                    valid_reg_add_mod(ram, gb + idx * m_sigma + sval, -1, q, ell)
            popcount_rev()
            for a, q in enumerate(primes):
                wb = W_lv[a]
                gb = G_lv[a]
                for idx in range(n * n):
                    sval = ram.read(sig_b + idx)
                    gval = valid_reg_get_mod(ram, gb + idx * m_sigma + sval, q)
                    valid_reg_add_mod(ram, wb + idx, gval + 1, q, ell)

            sign_j = -1 if ((r - j_fd) % 2 == 1) else 1
            for a, q in enumerate(primes):
                alpha_j = (s * rfact_inv[a] * sign_j * math.comb(r, j_fd)) % q
                catalytic_add_mat_pow_valid(ram, target_bases_q[a], W_lv[a], n, r, alpha_j, q, ell)

        # Simultaneous Cleanup (4 calls to level - 1: restores G, sigma, H, tau, and W!)
        for a, q in enumerate(primes):
            wb = W_lv[a]
            gb = G_lv[a]
            for idx in range(n * n):
                sval = ram.read(sig_b + idx)
                gval = valid_reg_get_mod(ram, gb + idx * m_sigma + sval, q)
                valid_reg_add_mod(ram, wb + idx, -gval, q, ell)
        popcount_fwd()
        for a, q in enumerate(primes):
            gb = G_lv[a]
            for idx in range(n * n):
                sval = ram.read(sig_b + idx)
                valid_reg_add_mod(ram, gb + idx * m_sigma + sval, +r, q, ell)
        popcount_rev()
        for a, q in enumerate(primes):
            wb = W_lv[a]
            gb = G_lv[a]
            for idx in range(n * n):
                sval = ram.read(sig_b + idx)
                gval = valid_reg_get_mod(ram, gb + idx * m_sigma + sval, q)
                valid_reg_add_mod(ram, wb + idx, gval - r, q, ell)

    # Top level: strictly O(log n) clean space (ZERO clean n x n buffers!).
    # Wrap top-level PopCount (sig_top += S mod m_sigma) in an 8-step mod-2 dirty-XOR
    # zero-test gadget using dirty bit-table G_top (size n^2 * m_sigma bits):
    #   1. R_top[idx] ^= G_top[idx, sig_top[idx]]
    #   2. top_popcount_fwd()    [Calls 1-2 to add_pow_crt(h - 1)]
    #   3. G_top[idx, sig_top[idx]] ^= 1
    #   4. top_popcount_rev()    [Calls 3-4 to add_pow_crt(h - 1); restores sig_top, H_top, tau_top]
    #   5. R_top[idx] ^= G_top[idx, sig_top[idx]] ^ 1  -> R_top now holds R_top_init XOR TC!
    #   6. top_popcount_fwd()    [Calls 5-6 to add_pow_crt(h - 1)]
    #   7. G_top[idx, sig_top[idx]] ^= 1               -> restores G_top bit-for-bit!
    #   8. top_popcount_rev()    [Calls 7-8 to add_pow_crt(h - 1); restores sig_top, H_top, tau_top]
    sig_top = sigma_bases[h - 1]
    tau_top = tau_bases[h - 1]
    H_top = H_bases[h - 1]

    def top_popcount_fwd() -> None:
        for a, q in enumerate(primes):
            tb = tau_top[a]
            hb = H_top[a]
            for idx in range(n * n):
                tval = valid_reg_get_mod(ram, tb + idx, q)
                ram.add_mod(sig_top + idx, -ram.read(hb + idx * q + tval))
        add_pow_crt(h - 1, tau_top, +1)
        for a, q in enumerate(primes):
            tb = tau_top[a]
            hb = H_top[a]
            for idx in range(n * n):
                tval = valid_reg_get_mod(ram, tb + idx, q)
                ram.add_mod(hb + idx * q + tval, -1)
        add_pow_crt(h - 1, tau_top, -1)
        for a, q in enumerate(primes):
            tb = tau_top[a]
            hb = H_top[a]
            for idx in range(n * n):
                tval = valid_reg_get_mod(ram, tb + idx, q)
                ram.add_mod(sig_top + idx, ram.read(hb + idx * q + tval) + 1)

    def top_popcount_rev() -> None:
        for a, q in enumerate(primes):
            tb = tau_top[a]
            hb = H_top[a]
            for idx in range(n * n):
                tval = valid_reg_get_mod(ram, tb + idx, q)
                ram.add_mod(sig_top + idx, -(ram.read(hb + idx * q + tval) + 1))
        add_pow_crt(h - 1, tau_top, +1)
        for a, q in enumerate(primes):
            tb = tau_top[a]
            hb = H_top[a]
            for idx in range(n * n):
                tval = valid_reg_get_mod(ram, tb + idx, q)
                ram.add_mod(hb + idx * q + tval, +1)
        add_pow_crt(h - 1, tau_top, -1)
        for a, q in enumerate(primes):
            tb = tau_top[a]
            hb = H_top[a]
            for idx in range(n * n):
                tval = valid_reg_get_mod(ram, tb + idx, q)
                ram.add_mod(sig_top + idx, +ram.read(hb + idx * q + tval))

    # Step 1: R_top ^= G_top[sig_top]
    for idx in range(n * n):
        sval = ram.read(sig_top + idx)
        ram.add_mod(R_top + idx, ram.read(G_top + idx * m_sigma + sval))
    # Step 2: sig_top += S [Calls 1-2]
    top_popcount_fwd()
    # Step 3: G_top[sig_top] ^= 1
    for idx in range(n * n):
        sval = ram.read(sig_top + idx)
        ram.add_mod(G_top + idx * m_sigma + sval, 1)
    # Step 4: restore sig_top, H_top, tau_top [Calls 3-4]
    top_popcount_rev()
    # Step 5: R_top ^= G_top[sig_top] ^ 1  (R_top now directly holds R_top_init XOR TC!)
    for idx in range(n * n):
        sval = ram.read(sig_top + idx)
        ram.add_mod(R_top + idx, ram.read(G_top + idx * m_sigma + sval) ^ 1)
    # Step 6: sig_top += S [Calls 5-6]
    top_popcount_fwd()
    # Step 7: G_top[sig_top] ^= 1 (restores G_top identically!)
    for idx in range(n * n):
        sval = ram.read(sig_top + idx)
        ram.add_mod(G_top + idx * m_sigma + sval, 1)
    # Step 8: restore sig_top, H_top, tau_top [Calls 7-8]
    top_popcount_rev()

    # External test harness reads dirty-XOR output from R_top, then uncomputes R_top & beta_star
    tc = [[(ram.read(R_top + i * n + j) ^ R_top_init[i * n + j]) for j in range(n)] for i in range(n)]
    for idx in range(n * n):
        if tc[idx // n][idx % n]:
            ram.add_mod(R_top + idx, 1)
    for addr, _q in q_reg_specs:
        ram.add_mod(addr, -beta_star)

    ram.assert_restored(snap_all, f"A3_2StageCRT(r={r},n={n})")

    expected_base_calls = 8 * ((4 * (r + 1)) ** (h - 1))
    assert ram.base_add_pow_calls == expected_base_calls, (
        f"A3 base calls mismatch: got {ram.base_add_pow_calls}, expected {expected_base_calls}"
    )

    return {
        "algorithm": "A3_two_stage_crt_telescoping",
        "n": n,
        "r": r,
        "h": h,
        "primes": primes,
        "k_primes": k_primes,
        "sum_primes": sum(primes),
        "m_sigma": m_sigma,
        "ell_bits": ell,
        "s_star": s_star,
        "shift_scans": shift_scans,
        "tc": tc,
        "base_add_pow_calls": ram.base_add_pow_calls,
        "expected_base_calls": expected_base_calls,
        "matmul_calls": ram.matmul_calls,
        "ram_reads": ram.reads,
        "ram_writes": ram.writes,
        "cat_words": len(ram.mem),
        "cat_bits": ram.total_bits(),
        "restored_exact": True,
    }


# ---------------------------------------------------------------------------
# Algorithm B1: Multi-Modulus CRT Matrix Powering ((I+A)^n mod p_j)
# ---------------------------------------------------------------------------

def run_algorithm_b1_crt_matpow(
    adj: List[List[int]],
    dirty_mode: str = "adversarial_high",
    seed: int = 500,
) -> Dict:
    """
    Deterministic Multi-Modulus CRT Matrix Powering:
    Loops over primes p_1, ..., p_M with prod p_j > n^n, computing (I+A)^n mod p_j
    into catalytic registers validated via Deterministic Strided-Shift Validation.
    All-Pairs Transitive Closure: B[i,j] = 1 iff exists p_j with ((I+A)^n)[i,j] != 0 mod p_j.
    """
    n = len(adj)
    B0 = i_plus_a(adj)
    primes = primes_above_with_product_gt(1, (n + 1) ** n)
    q_max = max(primes)
    n_reg = n * n
    two_ell = next_pow2_gt((n_reg + 1) * q_max - 1)
    ell = (two_ell - 1).bit_length()

    rng = random.Random(seed)
    ram = CatalyticRAM()
    R_base = ram.alloc(n_reg, two_ell, rng, dirty_mode)
    snap_all = ram.snapshot()

    tc = [[0] * n for _ in range(n)]
    for q in primes:
        specs = [(R_base + idx, q) for idx in range(n_reg)]
        s_star, _ = find_valid_strided_shift(ram, specs, ell, q_max)
        beta = (s_star * q_max) % two_ell
        for idx in range(n_reg):
            ram.add_mod(R_base + idx, beta)

        # Snapshot valid residues before adding (I+A)^n mod q
        before = [valid_reg_get_mod(ram, R_base + idx, q) for idx in range(n_reg)]
        M = mat_pow_mod(B0, n, q)
        ram.matmul_calls += max(1, n.bit_length())
        for i in range(n):
            for j in range(n):
                valid_reg_add_mod(ram, R_base + i * n + j, +M[i][j], q, ell)

        for i in range(n):
            for j in range(n):
                after = valid_reg_get_mod(ram, R_base + i * n + j, q)
                if (after - before[i * n + j]) % q != 0:
                    tc[i][j] = 1

        # Uncompute (I+A)^n mod q and unshift beta
        for i in range(n):
            for j in range(n):
                valid_reg_add_mod(ram, R_base + i * n + j, -M[i][j], q, ell)
        for idx in range(n_reg):
            ram.add_mod(R_base + idx, -beta)

    ram.assert_restored(snap_all, f"B1_CRT_MatPow(n={n})")
    return {
        "algorithm": "B1_crt_matpow",
        "n": n,
        "num_primes": len(primes),
        "max_prime": q_max,
        "ell_bits": ell,
        "tc": tc,
        "matmul_calls": ram.matmul_calls,
        "cat_words": len(ram.mem),
        "cat_bits": ram.total_bits(),
        "restored_exact": True,
    }


# ---------------------------------------------------------------------------
# Algorithm B2: CRT-Cook-Pyne (Deterministic Single-Pair O~(n^2 m) time, O~(n) cat space!)
# ---------------------------------------------------------------------------

def run_algorithm_b2_crt_cook_pyne(
    adj: List[List[int]],
    s: int,
    t: int,
    dirty_mode: str = "adversarial_high",
    seed: int = 600,
) -> Dict:
    """
    Deterministic CRT-Cook-Pyne Single-Pair STCONN(s, t):
    Combines Cook-Pyne (ITCS 2026, Thm 18 LIPIcs / Thm 17 arXiv:2509.06209; 2n alternating
    parity registers) with Deterministic Binary-Search Strided-Shift Register Validation
    over O(n) small primes p_j with prod p_j > (n + 1)^n.
    Strictly O(log n) clean space: holds ONLY 2 clean O(log n)-bit scalars (val0_t, val1_t)
    for the single target vertex t (ZERO clean O(n) arrays!).
    Complexity:
      - Clean space: O(log n)
      - Catalytic space: O~(n) (2n registers of O(log n) bits -- n-factor smaller than Thm 1!)
      - Deterministic time: O~(n^2 m) (n-factor faster than Cook-Pyne Thm 1 O~(n^3 m)!)
    """
    n = len(adj)
    # Build edge list including dummy self-loops (u, u) as required by Cook-Pyne Thm 18/17
    edges: List[Tuple[int, int]] = []
    for u in range(n):
        edges.append((u, u))
        for v in range(n):
            if u != v and adj[u][v] != 0:
                edges.append((u, v))

    primes = primes_above_with_product_gt(1, (n + 1) ** n)
    q_max = max(primes)
    n_reg = 2 * n
    two_ell = next_pow2_gt((n_reg + 1) * q_max - 1)
    ell = (two_ell - 1).bit_length()

    rng = random.Random(seed)
    ram = CatalyticRAM()
    R_base = ram.alloc(n_reg, two_ell, rng, dirty_mode)
    snap_all = ram.snapshot()

    def reg_addr(sigma: int, v: int) -> int:
        return R_base + sigma * n + v

    def layer_push(sigma: int, q: int) -> None:
        nxt = 1 - sigma
        for u, v in edges:
            uval = valid_reg_get_mod(ram, reg_addr(sigma, u), q)
            valid_reg_add_mod(ram, reg_addr(nxt, v), +uval, q, ell)

    def rev_layer_push(sigma: int, q: int) -> None:
        nxt = 1 - sigma
        for u, v in reversed(edges):
            uval = valid_reg_get_mod(ram, reg_addr(sigma, u), q)
            valid_reg_add_mod(ram, reg_addr(nxt, v), -uval, q, ell)

    st_reachable = 0  # single clean output bit
    total_push_steps = 0

    for q in primes:
        specs = [(R_base + idx, q) for idx in range(n_reg)]
        s_star, _ = find_valid_strided_shift(ram, specs, ell, q_max)
        beta = (s_star * q_max) % two_ell
        for idx in range(n_reg):
            ram.add_mod(R_base + idx, beta)

        final_sigma = n % 2
        # Strictly 2 clean O(log n)-bit scalars for target vertex t ONLY!
        val0_t = 0
        val1_t = 0
        for b in (0, 1):
            valid_reg_add_mod(ram, reg_addr(0, s), +b, q, ell)
            sigma = 0
            for _step in range(n):
                layer_push(sigma, q)
                sigma = 1 - sigma
                total_push_steps += len(edges)
            cur_t = valid_reg_get_mod(ram, reg_addr(final_sigma, t), q)
            if b == 0:
                val0_t = cur_t
            else:
                val1_t = cur_t
            for _step in range(n):
                sigma = 1 - sigma
                rev_layer_push(sigma, q)
                total_push_steps += len(edges)
            valid_reg_add_mod(ram, reg_addr(0, s), -b, q, ell)

        if (val1_t - val0_t) % q != 0:
            st_reachable = 1

        # Unshift beta (restores every bit of all 2n catalytic registers!)
        for idx in range(n_reg):
            ram.add_mod(R_base + idx, -beta)

    ram.assert_restored(snap_all, f"B2_CRTCookPyne(n={n},s={s},t={t})")
    return {
        "algorithm": "B2_crt_cook_pyne_single_pair",
        "n": n,
        "m": len(edges) - n,
        "s": s,
        "t": t,
        "st_reachable": st_reachable,
        "num_primes": len(primes),
        "max_prime": q_max,
        "ell_bits": ell,
        "total_push_steps": total_push_steps,
        "cat_words": len(ram.mem),
        "cat_bits": ram.total_bits(),
        "clean_target_scalars": 2,
        "restored_exact": True,
    }


# ---------------------------------------------------------------------------
# Pareto Frontier & Crossover Analysis
# ---------------------------------------------------------------------------

def compute_pareto_table() -> Dict:
    """Compute exact asymptotic exponents and crossovers across r and omega regimes."""
    omegas = {
        "schoolbook": 3.0,
        "strassen": math.log2(7.0),
        "alman2025": 2.371339,
        "family379_9_4": 2.25,
        "ideal": 2.0,
    }
    rs = [2, 4, 8, 16, 32, 64]
    rows = []
    for r in rs:
        exp_a0 = math.log(4 * (r + 1), r)          # Standalone 8-step FiniteDiff: 4(r+1)
        exp_a1 = math.log(2 * (r + 1), r)          # Telescoping #117 FiniteDiff: 2(r+1)
        exp_a2 = math.log(2 * r, r)                # Binary squaring 2r (d=1 MatMul)
        exp_a3 = math.log(4 * (r + 1), r)          # 2-Stage CRT Telescoping: 4(r+1)
        row = {
            "r": r,
            "recursion_exp_A0_4rp1": round(exp_a0, 6),
            "recursion_exp_A1_2rp1": round(exp_a1, 6),
            "recursion_exp_A2_2r": round(exp_a2, 6),
            "recursion_exp_A3_4rp1": round(exp_a3, 6),
            "cat_space_exp_A0_A1_A2": r + 1,
            "cat_space_A3": "n^{omega+o(1)} (or n^{2+o(1)} schoolbook)",
            "total_time_exp": {},
        }
        for name, w in omegas.items():
            row["total_time_exp"][name] = {
                "A0": round(w + exp_a0, 6),
                "A1": round(w + exp_a1, 6),
                "A2": round(w + exp_a2, 6) if name in ("schoolbook", "strassen") else None,
                "A3": round(w + exp_a3, 6),
            }
        rows.append(row)

    # Subpolynomial r = 2^{floor(sqrt(log n))} limit for A3
    a3_limit = {
        name: {
            "time_exp": round(w + 1.0, 6),
            "cat_space_exp": round(max(2.0, w), 6),
            "beats_cook_pyne_dense_n5_by": round(5.0 - (w + 1.0), 6),
            "beats_cook_pyne_sparse_n4_by": round(4.0 - (w + 1.0), 6),
            "beats_cook_pyne_allpairs_dense_n6_by": round(6.0 - (w + 1.0), 6),
            "crossover_m_vs_cook_pyne_n3m_exp": round(w - 2.0, 6),
            "crossover_m_vs_crt_cook_pyne_n2m_exp": round(w - 1.0, 6),
        }
        for name, w in omegas.items()
    }

    return {
        "omegas": {k: round(v, 6) for k, v in omegas.items()},
        "fixed_r_pareto": rows,
        "subpoly_r_A3_limit": a3_limit,
    }


def run_negative_control_p_path_diamonds() -> List[Dict]:
    """
    Negative Control 1: Construct explicit p-path and k*p-path diamond gadgets
    proving raw (I+A)^n mod p == 0 (false negative!) while true STCONN == 1.
    """
    cases = [
        ("diamond_p2_k1", 2, 1),
        ("diamond_p3_k1", 3, 1),
        ("diamond_p3_k2", 3, 2),
        ("diamond_p5_k1", 5, 1),
        ("diamond_p5_k2", 5, 2),
        ("diamond_p7_k1", 7, 1),
        ("diamond_p11_k1", 11, 1),
    ]
    results = []
    for name, p, k in cases:
        adj, s, t = build_p_path_diamond(p, k)
        n = len(adj)
        B0 = i_plus_a(adj)
        exact_walks_n = mat_pow_int(B0, n)[s][t]
        raw_mod_p = mat_pow_mod(B0, n, p)[s][t]
        truth = floyd_warshall_reachability(adj)[s][t]
        assert truth == 1
        assert exact_walks_n == k * p * math.comb(n, 2)
        assert raw_mod_p == 0, f"Expected false negative 0 mod {p}, got {raw_mod_p}"
        results.append({
            "name": name,
            "p": p,
            "k": k,
            "n": n,
            "s": s,
            "t": t,
            "exact_walks_len_n": exact_walks_n,
            "raw_mod_p": raw_mod_p,
            "ground_truth_stconn": truth,
            "raw_mod_p_false_negative": (raw_mod_p == 0 and truth == 1),
        })
    # Also multi-prime 2-stage diamond (3 x 5)
    adj, s, t = build_two_stage_diamond(3, 5)
    n = len(adj)
    B0 = i_plus_a(adj)
    exact_walks_n = mat_pow_int(B0, n)[s][t]
    raw_mod_3 = mat_pow_mod(B0, n, 3)[s][t]
    raw_mod_5 = mat_pow_mod(B0, n, 5)[s][t]
    truth = floyd_warshall_reachability(adj)[s][t]
    assert truth == 1 and raw_mod_3 == 0 and raw_mod_5 == 0
    results.append({
        "name": "multi_diamond_3x5",
        "p": [3, 5],
        "k": 1,
        "n": n,
        "s": s,
        "t": t,
        "exact_walks_len_n": exact_walks_n,
        "raw_mod_p": {"mod_3": raw_mod_3, "mod_5": raw_mod_5},
        "ground_truth_stconn": truth,
        "raw_mod_p_false_negative": True,
    })
    return results


if __name__ == "__main__":
    print("Running quick sanity check of catalytic_stconn_sim.py ...")
    neg = run_negative_control_p_path_diamonds()
    print(f"Negative Control 1: {len(neg)} diamond gadgets all confirmed false-negative under raw mod p.")
    suite = build_ground_truth_suite()
    g = suite[2]  # diamond_p3_k1_n5
    for fn, kw in [
        (run_algorithm_a0_standalone_8step, {"r": 2, "use_pow2_modulus": False}),
        (run_algorithm_a0_standalone_8step, {"r": 2, "use_pow2_modulus": True}),
        (run_algorithm_a1_telescoping, {"r": 2, "use_pow2_modulus": False}),
        (run_algorithm_a1_telescoping, {"r": 2, "use_pow2_modulus": True}),
        (run_algorithm_a2_binary_squaring_2r, {"r": 2}),
        (run_algorithm_a3_two_stage_crt, {"r": 2}),
        (run_algorithm_b1_crt_matpow, {}),
    ]:
        res = fn(g["adj"], **kw)
        assert res["tc"] == g["truth_tc"], f"{res['algorithm']} mismatch!"
        print(f"  PASS {res['algorithm']}: restored={res['restored_exact']}, cat_words={res['cat_words']}")
    res_b2 = run_algorithm_b2_crt_cook_pyne(g["adj"], g["s"], g["t"])
    assert res_b2["st_reachable"] == g["truth_st"]
    print(f"  PASS {res_b2['algorithm']}: restored={res_b2['restored_exact']}, cat_words={res_b2['cat_words']}")
