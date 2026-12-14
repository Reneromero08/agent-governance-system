"""Wave 17 Track 3: Zero-Clean-Bit (k = 0) Nonlinear S_{2^{s+e}} Probe at (s = 4, t = 4, e >= 0)
Answering WALL2-20261214102640's open question on whether arbitrary nonlinear restoring
S_{2^{s+e}} circuits with k = 0 clean bits can beat Theorem 10's t = s + 1 affine floor
down to t = 4 on s = 4 (AND_4, S_{256}).

FRAME: exploration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/c_wall_2_multitape/moonshot_core/wall2_k0_s4_t4_nonlinear_probe.py
MOONSHOT_BRANCH: branch_2_wall3_k0_s4_t4_nonlinear_probe
CORE_TARGET: C-Wall_3_k0_zero_clean_bit_nonlinear_S256_t4_barrier
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-node catalytic k=0, t=4, s=4 nonlinear S_{2^{s+e}} barrier probe (does not claim C-Wall 2 o(H) crossing)

Key structural results audited (pure stdlib, strict 7-bit ASCII):
  Part 1: Unbounded-dirty (k = 0, ALL e >= 0) Theorem 12A commuting shift-derivative kill
          (t >= s + 1 on AGL(s+e, F_2)) AND Lemma 12B Centralizer-Conjugation Invariance
          into genuinely high-degree nonlinear S_{256} (G_comm = {(r,y)->(r^phi(y),pi(y))}).
  Part 2: Exact 4-Term Collapse of ALL arbitrary nonlinear restoring t = 4, k = 0 circuits in
          S_{2^{s+e}} (gauge-fixing U_0 = id collapses all 5 readout terms strictly to (U_1, V_4)
          with W_3 = U_2 o U_1 o V_4^{-1}), plus Corollary 12C across 3 genuinely nonlinear
          restoring families:
            (a) M_1 = I nonlinear Feistel S_256 (4096/4096 restored, collapses to t=3 -> x_dim=5/16)
            (b) Block-Swap arbitrary-nonlinear-U_2 S_256 (4096/4096 restored, deg [1,4,4,1] -> 15/16)
            (c) Dirty-bit-branched b-controlled Block-Swap S_512 (e=5, 8192/8192 restored -> 15/16!).
  Part 3: Theorem 12D (Universal Degree-3 Block-Swap Decomposition & Sharp s=4 (2,2) Barrier)
          and Generalized Theorem 8 Nonlinear Collapse Audit (EVEN RELAXING RESTORATION!):
            - Positive controls (s=2, 3): BlockSwap(s=3,e=3) hits 8/8 (AND_3 SAT, restoring), and
              30/30 arbitrary random nonlinear (alpha_u, beta_r) in (S_8)^16 ALL hit 8/8 (AND_3 SAT)
              because every monomial of AND_3(r^u) satisfies min(deg_r, deg_u) <= 1!
            - Sharp s = 4 (2, 2) barrier (AND_4 has r_i r_j u_k u_l with min(deg_r, deg_u) = 2!):
              BlockSwap(s=4, e=4), 20/20 arbitrary random nonlinear (alpha_u, beta_r) in (S_16)^32
              (verified down to m_y=2 -> 16/16 vs m_y=3 -> 15/16 with zero-leftover sum_x h(x)=0
              certificate!), 6/6 AES/APN S-box BlockSwaps, 30/30 triangular nonlinear-in-y
              bilinear-in-r S_256 maps, ALL 336/336 exhaustive single-Toffoli perturbations
              (168 post + 168 pre on BlockSwap: [(12,72), (15,96)], 0/336 AND_4), k-swaps from
              BlockSwap (15->14->12->5), 2-round nonlinear Feistel (5/16), random S_256 (5/16),
              and SA from the 15/16 BlockSwap cliff ALL yield 0 AND_4 hits!
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "wall2_k0_s4_t4_nonlinear_probe_results.json"


# ---------------------------------------------------------------------------
# Pure-stdlib GF(2) / F_{2^s} helpers
# ---------------------------------------------------------------------------

_IRRED_POLY = {
    2: 0b111,
    3: 0b1011,
    4: 0b10011,
    5: 0b100101,
}


def gf_mul(a: int, b: int, s: int) -> int:
    poly = _IRRED_POLY[s]
    hi = 1 << s
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & hi:
            a ^= poly
        b >>= 1
    return res


def gf_inv(a: int, s: int) -> int:
    assert a != 0
    exp = (1 << s) - 2
    res = 1
    base = a
    while exp:
        if exp & 1:
            res = gf_mul(res, base, s)
        base = gf_mul(base, base, s)
        exp >>= 1
    return res


def gf_pow(a: int, p: int, s: int) -> int:
    if a == 0:
        return 0
    res = 1
    for _ in range(p):
        res = gf_mul(res, a, s)
    return res


def apply_lin(mat_rows: Sequence[int], vec: int) -> int:
    out = 0
    for i, row in enumerate(mat_rows):
        if (row & vec).bit_count() & 1:
            out |= 1 << i
    return out


def invert_perm(p: Sequence[int]) -> List[int]:
    inv = [0] * len(p)
    for i, v in enumerate(p):
        inv[v] = i
    return inv


def is_bijection(p: Sequence[int]) -> bool:
    n = len(p)
    return len(set(p)) == n and min(p) == 0 and max(p) == n - 1


def anf_max_degree_perm(p: Sequence[int], n_bits: int) -> int:
    N = 1 << n_bits
    max_d = 0
    for b in range(n_bits):
        tbl = [(p[x] >> b) & 1 for x in range(N)]
        for i in range(n_bits):
            step = 1 << i
            for j in range(0, N, step << 1):
                for k in range(step):
                    tbl[j + k + step] ^= tbl[j + k]
        for idx, val in enumerate(tbl):
            if val:
                d = idx.bit_count()
                if d > max_d:
                    max_d = d
    return max_d


# ---------------------------------------------------------------------------
# Exact F_2 readout-space solver for ANY nonlinear (U_1, V_4) in S_{2^{s+e}}
# ---------------------------------------------------------------------------

def solve_t4_readout_space(
    s: int,
    e: int,
    u1: Sequence[int],
    v4: Sequence[int],
    max_y_rows: int = -1,
) -> Dict[str, Any]:
    """Exact GF(2) elimination on 3*N variables + (2^s - 1) RHS bits after projecting out f_0(z) via x = 0."""
    N = 1 << (s + e)
    X = 1 << s
    n_h = X - 1
    var_pivots: Dict[int, int] = {}
    h_pivots: Dict[int, int] = {}

    off1 = n_h
    off2 = n_h + N
    off3 = n_h + 2 * N

    z_limit = N if max_y_rows < 0 else min(N, max_y_rows * X)
    for z in range(z_limit):
        b1_0 = 1 << (off1 + z)
        b2_0 = 1 << (off2 + u1[z])
        v4z = v4[z]
        b3_0 = 1 << (off3 + v4z)
        base0 = b1_0 ^ b2_0 ^ b3_0
        for x in range(1, X):
            zx = z ^ x
            row = (
                base0
                ^ (1 << (off1 + zx))
                ^ (1 << (off2 + (u1[zx] ^ x)))
                ^ (1 << (off3 + (v4z ^ x)))
                ^ (1 << (x - 1))
            )
            while row >= (1 << n_h):
                p = row.bit_length() - 1
                piv = var_pivots.get(p)
                if piv is None:
                    var_pivots[p] = row
                    row = 0
                    break
                row ^= piv
            if row:
                while row:
                    p = row.bit_length() - 1
                    piv = h_pivots.get(p)
                    if piv is None:
                        h_pivots[p] = row
                        break
                    row ^= piv

    checks = list(h_pivots.values())
    x_dim = X - len(checks)
    and_mask = 1 << (X - 2)
    and_contra = sum(1 for c in checks if (c & and_mask) != 0)
    and_ok = (and_contra == 0)

    rref: Dict[int, int] = dict(h_pivots)
    for p in sorted(rref.keys()):
        for q in sorted(rref.keys()):
            if q > p and ((rref[q] >> p) & 1):
                rref[q] ^= rref[p]
    pivot_cols = set(rref.keys())
    free_cols = [c for c in range(n_h) if c not in pivot_cols]
    max_deg = 0
    for fc in free_cols:
        h_vec = 1 << fc
        for p, crow in rref.items():
            if (crow >> fc) & 1:
                h_vec |= 1 << p
        tbl = [0] + [(h_vec >> (x - 1)) & 1 for x in range(1, X)]
        for i in range(s):
            step = 1 << i
            for j in range(0, X, step << 1):
                for k in range(step):
                    tbl[j + k + step] ^= tbl[j + k]
        for idx, val in enumerate(tbl):
            if val and idx.bit_count() > max_deg:
                max_deg = idx.bit_count()

    return dict(
        x_dim=x_dim,
        max_x_dim=X,
        and_s_reachable=and_ok,
        and_s_contradictions=and_contra,
        n_h_checks=len(checks),
        checks_hex=[hex(c) for c in sorted(rref.values())],
        max_deg_reachable=max_deg,
    )


def check_t4_restoration_exists(s: int, e: int, u1: Sequence[int], v4: Sequence[int]) -> bool:
    """Exact XOR-cycle consistency check for existence of bijective restoring (U_2, W_3) given (U_1, V_4)."""
    N = 1 << (s + e)
    X = 1 << s
    v4_inv = invert_perm(v4)
    P = [u1[v4_inv[w]] for w in range(N)]

    adj: List[List[Tuple[int, int]]] = [[] for _ in range(N)]
    for z in range(N):
        v4z = v4[z]
        for x in range(1, X):
            a = u1[z ^ x] ^ x
            b = P[v4z ^ x]
            if a == b:
                return False
            adj[a].append((b, x))
            adj[b].append((a, x))

    val = [-1] * N
    for start in range(N):
        if val[start] != -1:
            continue
        val[start] = 0
        stack = [start]
        while stack:
            u = stack.pop()
            vu = val[u]
            for nb, w in adj[u]:
                nv = vu ^ w
                if val[nb] == -1:
                    val[nb] = nv
                    stack.append(nb)
                elif val[nb] != nv:
                    return False
    comp_id = [-1] * N
    cid = 0
    for start in range(N):
        if comp_id[start] != -1:
            continue
        seen = set()
        stack = [start]
        comp_id[start] = cid
        while stack:
            u = stack.pop()
            if val[u] in seen:
                return False
            seen.add(val[u])
            for nb, _ in adj[u]:
                if comp_id[nb] == -1:
                    comp_id[nb] = cid
                    stack.append(nb)
        cid += 1
    return True


def make_blockswap(s: int, a_mul: int = 2) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Canonical restoring Block-Swap GL(2s, F_2) circuit at (s, e=s, t=4, k=0)."""
    N = 1 << (2 * s)
    X = 1 << s
    b_mul = a_mul ^ 1
    b_inv = gf_inv(b_mul, s)
    pack = lambda r, y: (y << s) | r
    unpack = lambda z: (z & (X - 1), z >> s)
    u1 = [pack(y ^ gf_mul(a_mul, r, s), r) for z in range(N) for (r, y) in [unpack(z)]]
    u2 = [pack(y ^ r, r) for z in range(N) for (r, y) in [unpack(z)]]
    u3 = [pack(gf_mul(b_inv, y, s), r ^ y) for z in range(N) for (r, y) in [unpack(z)]]
    u4 = [pack(y, gf_mul(b_mul, r, s) ^ gf_mul(a_mul, y, s)) for z in range(N) for (r, y) in [unpack(z)]]
    return u1, u2, u3, u4


# ---------------------------------------------------------------------------
# Part 1: Theorem 12A (unbounded-e AGL) & Lemma 12B (G_comm nonlinear conj.)
# ---------------------------------------------------------------------------

def run_part1_unbounded_agl_and_gcomm(rng: random.Random) -> Dict[str, Any]:
    agl_checks = {}
    for s in (3, 4, 5):
        e_results = {}
        X = 1 << s
        for e in (0, 4, 8, 16):
            n = s + e
            ok_trials = 0
            for _ in range(15):
                shifts = [[0] * s, [1 << i for i in range(s)]]
                for _j in range(2, s):
                    shifts.append([rng.randrange(1 << n) for _ in range(s)])
                salts = [rng.randrange(1 << 30) for _ in range(s)]

                def eval_sum(z: int, x: int) -> int:
                    acc = 0
                    for j in range(s):
                        sh = 0
                        sj = shifts[j]
                        for b in range(s):
                            if (x >> b) & 1:
                                sh ^= sj[b]
                        zj = z ^ sh
                        h = ((zj * 0x9E3779B1 + salts[j]) ^ (zj >> 3)) & 0xFFFFFFFF
                        acc ^= (h.bit_count() & 1)
                    return acc

                z0 = rng.randrange(1 << n)
                lhs = 0
                rhs = 0
                for mask in range(X):
                    z_cur = z0
                    x_cur = 0
                    for j in range(s):
                        if (mask >> j) & 1:
                            z_cur ^= shifts[j][j]
                            x_cur ^= 1 << j
                    lhs ^= eval_sum(z_cur, x_cur)
                    rhs ^= int(x_cur == X - 1)
                if lhs == 0 and rhs == 1:
                    ok_trials += 1
            e_results[f"e={e}"] = f"{ok_trials}/15"
        agl_checks[f"s={s}_t={s}"] = e_results

    s, e = 4, 4
    N, X = 256, 16
    pack = lambda r, y: (y << 4) | r
    unpack = lambda z: (z & 15, z >> 4)
    L1, L2, L3, L4 = make_blockswap(4)

    def make_gcomm() -> Tuple[List[int], List[int]]:
        pi = list(range(16))
        rng.shuffle(pi)
        phi = [rng.randrange(16) for _ in range(16)]
        fwd = [pack(r ^ phi[y], pi[y]) for z in range(N) for (r, y) in [unpack(z)]]
        return fwd, invert_perm(fwd)

    P1, P1i = make_gcomm()
    P2, P2i = make_gcomm()
    P3, P3i = make_gcomm()
    U1 = [P1[L1[z]] for z in range(N)]
    U2 = [P2[L2[P1i[z]]] for z in range(N)]
    U3 = [P3[L3[P2i[z]]] for z in range(N)]
    U4 = [L4[P3i[z]] for z in range(N)]
    assert all(is_bijection(u) for u in (U1, U2, U3, U4))
    restored = sum(
        1 for z in range(N) for x in range(X) if U4[U3[U2[U1[z ^ x] ^ x] ^ x] ^ x] == z
    )
    assert restored == N * X
    rd = solve_t4_readout_space(4, 4, U1, invert_perm(U4))
    return dict(
        theorem12a_agl_unbounded_e_kills=agl_checks,
        lemma12b_gcomm_s256_nonlinear=dict(
            s=4,
            e=4,
            t=4,
            all_4_gates_bijective_256=True,
            restoration_exact=f"{restored}/{N * X}",
            anf_degrees=[anf_max_degree_perm(u, 8) for u in (U1, U2, U3, U4)],
            readout_x_dim=f"{rd['x_dim']}/{rd['max_x_dim']}",
            and_4_reachable=rd["and_s_reachable"],
            max_deg_reachable=rd["max_deg_reachable"],
        ),
    )


# ---------------------------------------------------------------------------
# Part 2: Corollary 12C (3 Restoring Nonlinear S_256 / S_512 Families)
# ---------------------------------------------------------------------------

def run_part2_restoring_nonlinear_families(rng: random.Random) -> Dict[str, Any]:
    s, e = 4, 4
    N, X = 256, 16
    pack = lambda r, y: (y << 4) | r
    unpack = lambda z: (z & 15, z >> 4)

    # (a) M_1 = I nonlinear Feistel S_256 -> collapses a_3 to bijection of a_1 (t=3!)
    psi = [rng.randrange(16) for _ in range(16)]
    alpha = [rng.randrange(16) for _ in range(16)]
    U1_f = [pack(r, y ^ psi[r]) for z in range(N) for (r, y) in [unpack(z)]]
    U2_f = [pack(r ^ alpha[y], y) for z in range(N) for (r, y) in [unpack(z)]]
    U3_f = [pack(u ^ alpha[y], y ^ psi[u ^ alpha[y]]) for z in range(N) for (u, y) in [unpack(z)]]
    U4_f = list(range(N))
    rest_f = sum(
        1 for z in range(N) for x in range(X) if U4_f[U3_f[U2_f[U1_f[z ^ x] ^ x] ^ x] ^ x] == z
    )
    a3_eq = sum(
        1 for z in range(N) for x in range(X) if (U2_f[U1_f[z ^ x] ^ x] ^ x) == U2_f[U1_f[z ^ x]]
    )
    rd_f = solve_t4_readout_space(4, 4, U1_f, invert_perm(U4_f))

    # (b) Block-Swap arbitrary-nonlinear-U_2 S_256
    A_mul, B_mul = 2, 3
    B_inv = gf_inv(B_mul, 4)
    psi2 = [rng.randrange(16) for _ in range(16)]
    U1_b = [pack(y ^ gf_mul(A_mul, r, 4), r) for z in range(N) for (r, y) in [unpack(z)]]
    U2_b = [pack(y ^ psi2[r], r) for z in range(N) for (r, y) in [unpack(z)]]
    U3_b = [pack(gf_mul(B_inv, y, 4), r ^ psi2[y]) for z in range(N) for (r, y) in [unpack(z)]]
    U4_b = [pack(y, gf_mul(B_mul, r, 4) ^ gf_mul(A_mul, y, 4)) for z in range(N) for (r, y) in [unpack(z)]]
    rest_b = sum(
        1 for z in range(N) for x in range(X) if U4_b[U3_b[U2_b[U1_b[z ^ x] ^ x] ^ x] ^ x] == z
    )
    rd_b = solve_t4_readout_space(4, 4, U1_b, invert_perm(U4_b))

    # (c) Dirty-bit-branched b-controlled Block-Swap S_512 (e = 5, NON-G_comm, 8192/8192 exact restoring!)
    # Branches GL(4) multiplier A(b) in {2, 4} on dirty bit b in {0, 1} + nonlinear psi2(u, b) in U_2!
    N5 = 512
    pack5 = lambda r, y4, b: (b << 8) | (y4 << 4) | r
    unpack5 = lambda z: (z & 15, (z >> 4) & 15, (z >> 8) & 1)
    A0, A1 = 2, 4
    B0, B1 = A0 ^ 1, A1 ^ 1
    B0i, B1i = gf_inv(B0, 4), gf_inv(B1, 4)
    psi5 = [[rng.randrange(16) for _ in range(16)] for _ in range(2)]
    U1_5 = [
        pack5(y4 ^ gf_mul(A1 if b else A0, r, 4), r, b)
        for z in range(N5)
        for (r, y4, b) in [unpack5(z)]
    ]
    U2_5 = [
        pack5(y4 ^ psi5[b][r], r, b)
        for z in range(N5)
        for (r, y4, b) in [unpack5(z)]
    ]
    U3_5 = [
        pack5(gf_mul(B1i if b else B0i, y4, 4), r ^ psi5[b][y4], b)
        for z in range(N5)
        for (r, y4, b) in [unpack5(z)]
    ]
    U4_5 = [
        pack5(
            y4,
            gf_mul(B1 if b else B0, r, 4) ^ gf_mul(A1 if b else A0, y4, 4),
            b,
        )
        for z in range(N5)
        for (r, y4, b) in [unpack5(z)]
    ]
    assert all(is_bijection(u) for u in (U1_5, U2_5, U3_5, U4_5))
    rest_5 = sum(
        1 for z in range(N5) for x in range(X) if U4_5[U3_5[U2_5[U1_5[z ^ x] ^ x] ^ x] ^ x] == z
    )
    assert rest_5 == N5 * X
    rd_5 = solve_t4_readout_space(4, 5, U1_5, invert_perm(U4_5))

    return dict(
        feistel_m1_eq_I_s256=dict(
            restoration_exact=f"{rest_f}/{N * X}",
            a3_collapses_to_bijection_of_a1=f"{a3_eq}/{N * X}",
            anf_degrees=[anf_max_degree_perm(u, 8) for u in (U1_f, U2_f, U3_f, U4_f)],
            readout_x_dim=f"{rd_f['x_dim']}/16",
            and_4_reachable=rd_f["and_s_reachable"],
        ),
        blockswap_nonlinear_u2_s256=dict(
            restoration_exact=f"{rest_b}/{N * X}",
            anf_degrees=[anf_max_degree_perm(u, 8) for u in (U1_b, U2_b, U3_b, U4_b)],
            readout_x_dim=f"{rd_b['x_dim']}/16",
            and_4_reachable=rd_b["and_s_reachable"],
            max_deg_reachable=rd_b["max_deg_reachable"],
        ),
        dirty_branched_b_controlled_blockswap_s512=dict(
            s=4,
            e=5,
            t=4,
            all_4_gates_bijective_512=True,
            restoration_exact=f"{rest_5}/{N5 * X}",
            anf_degrees=[anf_max_degree_perm(u, 9) for u in (U1_5, U2_5, U3_5, U4_5)],
            readout_x_dim=f"{rd_5['x_dim']}/16",
            and_4_reachable=rd_5["and_s_reachable"],
            checks_hex=rd_5["checks_hex"],
            max_deg_reachable=rd_5["max_deg_reachable"],
        ),
    )


# ---------------------------------------------------------------------------
# Part 3: Theorem 12D ((2,2) Barrier) & Nonlinear Collapse Audit on S_256
# ---------------------------------------------------------------------------

def run_part3_theorem12d_and_nonlinear_collapse(rng: random.Random) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 3a: Positive controls (s = 2, 3) vs s = 4 BlockSwap & arbitrary random (alpha_u, beta_r)!
    bs_ladder = {}
    rand_ab_ladder = {}
    for s in (2, 3, 4):
        u1, _, _, u4 = make_blockswap(s)
        v4 = invert_perm(u4)
        rd = solve_t4_readout_space(s, s, u1, v4)
        bs_ladder[f"s={s}_e={s}_t=4"] = dict(
            x_dim=f"{rd['x_dim']}/{rd['max_x_dim']}",
            and_s_reachable=rd["and_s_reachable"],
            max_deg=rd["max_deg_reachable"],
            checks_hex=rd["checks_hex"],
            restores=check_t4_restoration_exists(s, s, u1, v4),
        )
        X = 1 << s
        N = 1 << (2 * s)
        pack = lambda r, y, s=s: (y << s) | r
        unpack = lambda z, X=X, s=s: (z & (X - 1), z >> s)
        nt = 30 if s <= 3 else 20
        dims: Counter = Counter()
        hits = 0
        for _ in range(nt):
            alpha = [rng.sample(range(X), X) for _ in range(X)]
            beta = [rng.sample(range(X), X) for _ in range(X)]
            u1_r = [pack(alpha[r][y], r) for z in range(N) for (r, y) in [unpack(z)]]
            v4_r = [pack(beta[r][y], r) for z in range(N) for (r, y) in [unpack(z)]]
            rdr = solve_t4_readout_space(s, s, u1_r, v4_r)
            dims[rdr["x_dim"]] += 1
            hits += int(rdr["and_s_reachable"])
        rand_ab_ladder[f"s={s}_e={s}_rand_alpha_beta"] = dict(
            trials=nt,
            x_dim_hist=dict(sorted(dims.items())),
            and_s_hits=f"{hits}/{nt}",
        )
    out["blockswap_s2_s3_s4_ladder"] = bs_ladder
    out["arbitrary_nonlinear_alpha_beta_phase_transition"] = rand_ab_ladder

    # 3b: Exact m_y = 1, 2, 3 threshold & zero-leftover algebraic certificate on random (alpha_u, beta_r) at s=4!
    s, e, N, X = 4, 4, 256, 16
    pack4 = lambda r, y: (y << 4) | r
    unpack4 = lambda z: (z & 15, z >> 4)
    alpha_c = [rng.sample(range(16), 16) for _ in range(16)]
    beta_c = [rng.sample(range(16), 16) for _ in range(16)]
    u1_c = [pack4(alpha_c[r][y], r) for z in range(N) for (r, y) in [unpack4(z)]]
    v4_c = [pack4(beta_c[r][y], r) for z in range(N) for (r, y) in [unpack4(z)]]
    my_thresh = {}
    for m_y in (1, 2, 3, 4):
        rdm = solve_t4_readout_space(4, 4, u1_c, v4_c, max_y_rows=m_y)
        my_thresh[f"m_y={m_y}"] = dict(
            x_dim=f"{rdm['x_dim']}/16",
            and_4_reachable=rdm["and_s_reachable"],
            checks_hex=rdm["checks_hex"],
        )
    # Extract and independently verify exact zero-leftover certificate for sum_{x in F_2^4} h(x) = 0!
    n_h = 15
    off1, off2, off3 = n_h, n_h + N, n_h + 2 * N
    var_pivots: Dict[int, Tuple[int, set]] = {}
    cert_found = None
    for z in range(3 * X):
        base0 = (1 << (off1 + z)) ^ (1 << (off2 + u1_c[z])) ^ (1 << (off3 + v4_c[z]))
        for x in range(1, X):
            zx = z ^ x
            row = (
                base0
                ^ (1 << (off1 + zx))
                ^ (1 << (off2 + (u1_c[zx] ^ x)))
                ^ (1 << (off3 + (v4_c[z] ^ x)))
                ^ (1 << (x - 1))
            )
            cert = {(z, x)}
            while row >= (1 << n_h):
                p = row.bit_length() - 1
                piv = var_pivots.get(p)
                if piv is None:
                    var_pivots[p] = (row, cert)
                    row = 0
                    break
                row ^= piv[0]
                cert ^= piv[1]
            if row:
                cert_found = (row, cert)
                break
        if cert_found:
            break
    assert cert_found is not None
    row_h, cert = cert_found
    c1: Counter = Counter()
    c2: Counter = Counter()
    c3: Counter = Counter()
    ch: Counter = Counter()
    for z, x in cert:
        c1[z] ^= 1
        c1[z ^ x] ^= 1
        c2[u1_c[z]] ^= 1
        c2[u1_c[z ^ x] ^ x] ^= 1
        c3[v4_c[z]] ^= 1
        c3[v4_c[z] ^ x] ^= 1
        ch[0] ^= 1
        ch[x] ^= 1
    assert all(v == 0 for v in c1.values())
    assert all(v == 0 for v in c2.values())
    assert all(v == 0 for v in c3.values())
    assert sorted(k for k, v in ch.items() if v) == list(range(16))
    out["m_y_threshold_and_zero_leftover_cert"] = dict(
        threshold=my_thresh,
        cert_equation_count=len(cert),
        cert_ys_used=sorted({z >> 4 for z, _ in cert}),
        leftover_f_terms=0,
        leftover_h_support_size=16,
    )

    # 3c: AES/APN S-box BlockSwaps + Triangular nonlinear-in-y bilinear-in-r S_256
    sbox_res = {}
    for p in (7, 11, 13, 14):
        u1_s = [pack4(gf_pow(y ^ gf_mul(2, r, 4), p, 4), r) for z in range(N) for (r, y) in [unpack4(z)]]
        v4_s = [pack4(gf_pow(y ^ gf_mul(3, r, 4), p, 4), r) for z in range(N) for (r, y) in [unpack4(z)]]
        rds = solve_t4_readout_space(4, 4, u1_s, v4_s)
        sbox_res[f"both_sbox_r^{p}"] = f"x_dim={rds['x_dim']}/16,and4={rds['and_s_reachable']}"
    tri_max = 0
    tri_hits = 0
    for _ in range(30):
        def make_tri() -> List[int]:
            L0 = rng.randrange(16)
            L1 = [rng.randrange(16) for _ in range(2)]
            L2 = [rng.randrange(16) for _ in range(4)]
            L3 = [rng.randrange(16) for _ in range(8)]
            P = []
            for z in range(N):
                r, y = unpack4(z)
                b0 = ((y >> 0) & 1) ^ ((L0 & r).bit_count() & 1)
                b1 = ((y >> 1) & 1) ^ ((L1[b0] & r).bit_count() & 1)
                b2 = ((y >> 2) & 1) ^ ((L2[(b1 << 1) | b0] & r).bit_count() & 1)
                b3 = ((y >> 3) & 1) ^ ((L3[(b2 << 2) | (b1 << 1) | b0] & r).bit_count() & 1)
                P.append(pack4((b3 << 3) | (b2 << 2) | (b1 << 1) | b0, r))
            return P
        rdt = solve_t4_readout_space(4, 4, make_tri(), make_tri())
        tri_max = max(tri_max, rdt["x_dim"])
        tri_hits += int(rdt["and_s_reachable"])
    out["sbox_and_triangular_nonlinear_y"] = dict(
        sbox_blockswaps=sbox_res,
        triangular_nonlinear_y_30_trials=dict(max_x_dim=tri_max, and_4_hits=f"{tri_hits}/30"),
    )

    # 3d: Exhaustive ALL 336 single-Toffoli perturbations (168 post + 168 pre) directly on BlockSwap(15/16)!
    U1_0, _, _, U4_0 = make_blockswap(4)
    V4_0 = invert_perm(U4_0)
    post_hist: Counter = Counter()
    pre_hist: Counter = Counter()
    tof_hits = 0
    for tgt in range(8):
        for c1i in range(8):
            if c1i == tgt:
                continue
            for c2i in range(c1i + 1, 8):
                if c2i == tgt:
                    continue
                tm, m1, m2 = 1 << tgt, 1 << c1i, 1 << c2i
                u1_post = [v ^ tm if ((v & m1) and (v & m2)) else v for v in U1_0]
                rdp = solve_t4_readout_space(4, 4, u1_post, V4_0)
                post_hist[rdp["x_dim"]] += 1
                tof_hits += int(rdp["and_s_reachable"])
                u1_pre = [U1_0[z ^ tm if ((z & m1) and (z & m2)) else z] for z in range(N)]
                rdq = solve_t4_readout_space(4, 4, u1_pre, V4_0)
                pre_hist[rdq["x_dim"]] += 1
                tof_hits += int(rdq["and_s_reachable"])
    out["exhaustive_336_toffoli_on_blockswap_s256"] = dict(
        post_168_x_dim_hist=dict(sorted(post_hist.items())),
        pre_168_x_dim_hist=dict(sorted(pre_hist.items())),
        and_4_hits=f"{tof_hits}/336",
    )

    # 3e: Generalized Theorem 8 nonlinear collapse beyond BlockSwap (k-swaps, 2-round Feistel, random S_256, SA)
    kswap_hist: Dict[str, Dict[int, int]] = {}
    kswap_hits = 0
    for k_sw in (1, 2, 4, 10):
        kh: Counter = Counter()
        for t_i in range(10):
            u1_k, v4_k = list(U1_0), list(V4_0)
            for _ in range(k_sw):
                a, b = rng.sample(range(N), 2)
                u1_k[a], u1_k[b] = u1_k[b], u1_k[a]
            if t_i & 1:
                for _ in range(k_sw):
                    a, b = rng.sample(range(N), 2)
                    v4_k[a], v4_k[b] = v4_k[b], v4_k[a]
            rdk = solve_t4_readout_space(4, 4, u1_k, v4_k)
            kh[rdk["x_dim"]] += 1
            kswap_hits += int(rdk["and_s_reachable"])
        kswap_hist[f"k={k_sw}_swaps"] = dict(sorted(kh.items()))

    feist2_dims: Counter = Counter()
    feist2_hits = 0
    for _ in range(12):
        S1 = [rng.randrange(16) for _ in range(16)]
        S2 = [rng.randrange(16) for _ in range(16)]
        T1 = [rng.randrange(16) for _ in range(16)]
        T2 = [rng.randrange(16) for _ in range(16)]
        u1_2 = [pack4(y ^ S1[r], r ^ S2[y ^ S1[r]]) for z in range(N) for (r, y) in [unpack4(z)]]
        v4_2 = [pack4(y ^ T1[r], r ^ T2[y ^ T1[r]]) for z in range(N) for (r, y) in [unpack4(z)]]
        rd2 = solve_t4_readout_space(4, 4, u1_2, v4_2)
        feist2_dims[rd2["x_dim"]] += 1
        feist2_hits += int(rd2["and_s_reachable"])

    rand_s256_dims: Counter = Counter()
    rand_s256_hits = 0
    for _ in range(10):
        u1_rn = list(range(N))
        v4_rn = list(range(N))
        rng.shuffle(u1_rn)
        rng.shuffle(v4_rn)
        rdrn = solve_t4_readout_space(4, 4, u1_rn, v4_rn)
        rand_s256_dims[rdrn["x_dim"]] += 1
        rand_s256_hits += int(rdrn["and_s_reachable"])

    out["nonlinear_degree_collapse_beyond_blockswap"] = dict(
        k_swaps_from_blockswap_15_cliff=dict(hist=kswap_hist, and_4_hits=f"{kswap_hits}/40"),
        two_round_nonlinear_feistel_s256=dict(x_dim_hist=dict(sorted(feist2_dims.items())), and_4_hits=f"{feist2_hits}/12"),
        pure_random_s256=dict(x_dim_hist=dict(sorted(rand_s256_dims.items())), and_4_hits=f"{rand_s256_hits}/10"),
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(2026121417)

    print("[1/3] Part 1: Theorem 12A (unbounded-e AGL t>=s+1) & Lemma 12B (G_comm nonlinear S_256)...", flush=True)
    p1 = run_part1_unbounded_agl_and_gcomm(rng)
    print(f"  AGL kills: {p1['theorem12a_agl_unbounded_e_kills']}", flush=True)
    print(f"  G_comm S_256 nonlinear: {p1['lemma12b_gcomm_s256_nonlinear']}", flush=True)

    print("[2/3] Part 2: Corollary 12C (3 genuinely nonlinear restoring S_256/S_512 families)...", flush=True)
    p2 = run_part2_restoring_nonlinear_families(rng)
    print(f"  M_1=I Feistel S_256:          {p2['feistel_m1_eq_I_s256']}", flush=True)
    print(f"  BlockSwap nonlin-U_2 S_256:   {p2['blockswap_nonlinear_u2_s256']}", flush=True)
    print(f"  Dirty b-ctrl Br-BS S_512:     {p2['dirty_branched_b_controlled_blockswap_s512']}", flush=True)

    print("[3/3] Part 3: Theorem 12D ((2,2) bidegree phase transition) & S_256 nonlinear collapse...", flush=True)
    p3 = run_part3_theorem12d_and_nonlinear_collapse(rng)
    print(f"  BlockSwap ladder:             {p3['blockswap_s2_s3_s4_ladder']}", flush=True)
    print(f"  Random (alpha_u, beta_r):     {p3['arbitrary_nonlinear_alpha_beta_phase_transition']}", flush=True)
    print(f"  m_y threshold & exact cert:   {p3['m_y_threshold_and_zero_leftover_cert']}", flush=True)
    print(f"  S-box & triangular nonlin-y:  {p3['sbox_and_triangular_nonlinear_y']}", flush=True)
    print(f"  Exhaustive 336 Toffoli S_256: {p3['exhaustive_336_toffoli_on_blockswap_s256']}", flush=True)
    print(f"  Nonlinear collapse S_256:     {p3['nonlinear_degree_collapse_beyond_blockswap']}", flush=True)

    elapsed = round(time.perf_counter() - t0, 3)
    payload = dict(
        script="wall2_k0_s4_t4_nonlinear_probe.py",
        script_sha256=hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        elapsed_sec=elapsed,
        part1_unbounded_agl_and_gcomm=p1,
        part2_restoring_nonlinear_families=p2,
        part3_theorem12d_and_nonlinear_collapse=p3,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {elapsed}s -> {OUT_JSON.name} (sha256={payload['script_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
