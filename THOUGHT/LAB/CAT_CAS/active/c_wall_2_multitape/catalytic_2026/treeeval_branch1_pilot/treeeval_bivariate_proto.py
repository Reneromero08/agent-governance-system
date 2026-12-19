#!/usr/bin/env python3
"""
treeeval_bivariate_proto.py
Real, UNWRAPPED (2^H leaves, ZERO mod-8 wrap) recursive catalytic TreeEval(H, b)
prototype for H = 1..4, b = 2, 3 comparing:
  1. Cook-Mertz F_p interpolation
  2. Monolithic HPR Z_6 (t=4, h(2^{2b}))
  3. Naive Product Bivariate HPR Z_6 (t=16, 2*h(2^b))
  4. Non-Product Optimal Bivariate HPR Z_6 (t=t*(2)=12, 2*h(2^b))

Includes:
  - Custody: SHA-256 bit-exact restore check on BOTH child registers at every node
  - Live: 100% exact root decoding vs direct unwrapped tree evaluation
  - Wrong-involution negative control: passes Custody (100% SHA-256), fails Live
  - Corrupt-uncompute negative control: fails Custody (caught by SHA-256)

MOONSHOT_BRANCH: c_wall_3_branch_1_treeeval_in_L
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: OPEN
"""

from __future__ import annotations
import base64
import hashlib
import math
import random
import zlib
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

# ============================================================================
# 1. Verified Z_6 Matching-Vector Families (S = {1, 3, 4}, diag = 0)
# ============================================================================

_MV64_B64 = (
    "eNrFk1mOwzAMQ68kgbz/2RproRQ0wWC+arQoaz9TjOWY5wDg5mx56ZLIySMJNnD9olkmHOw4EGIJlXBqG3yZhVua8Wh5oSWaZQP0nZGKkDU0i8zg22yxZZa6kx3NmCwmgZIeHkzA0ds8Holix2HMTo5mx0xsnnsbmGaPLonaFns6g9N3RhM7DhfcLOG3jNWeHf1YVDKH1TmcGgZdGGvAYNXB2NZXw4B1udphzMyGHbOJ7qZkrroIVhfGLheNR80rXQ1QyzgL0hQ7sBFf69sDbgOM24vGCE1CRVvzNed9vfVpR01yDJ/1rvn8nHNWu869/maXGbTw637wr57smu/PmTpepPqat/w6y/gTr5fl5x/9+ADl+A8j"
)

def _factor_mod_p(M: List[List[int]], p: int) -> Tuple[List[List[int]], List[List[int]]]:
    N = len(M)
    R = [[x % p for x in row] for row in M]
    piv_cols = []
    r = 0
    for c in range(N):
        piv = next((i for i in range(r, N) if R[i][c] % p != 0), None)
        if piv is None:
            continue
        R[r], R[piv] = R[piv], R[r]
        inv = pow(R[r][c], p - 2, p)
        R[r] = [(x * inv) % p for x in R[r]]
        for i in range(N):
            if i != r and R[i][c] != 0:
                f = R[i][c]
                R[i] = [(R[i][j] - f * R[r][j]) % p for j in range(N)]
        piv_cols.append(c)
        r += 1
    Vt = R[:r]
    U = [[M[i][c] % p for c in piv_cols] for i in range(N)]
    V = [[Vt[k][j] for k in range(r)] for j in range(N)]
    return U, V

def _crt_mv(M2: List[List[int]], M3: List[List[int]]) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], int]:
    N = len(M2)
    U2, V2 = _factor_mod_p(M2, 2)
    U3, V3 = _factor_mod_p(M3, 3)
    r2, r3 = len(U2[0]), len(U3[0])
    h = max(r2, r3)
    U = []
    V = []
    for i in range(N):
        u_row = []
        v_row = []
        for k in range(h):
            u2 = U2[i][k] if k < r2 else 0
            u3 = U3[i][k] if k < r3 else 0
            v2 = V2[i][k] if k < r2 else 0
            v3 = V3[i][k] if k < r3 else 0
            u_row.append((3 * u2 + 4 * u3) % 6)
            v_row.append((3 * v2 + 4 * v3) % 6)
        U.append(tuple(u_row))
        V.append(tuple(v_row))
    # Verify MV property
    for i in range(N):
        for j in range(N):
            ip = sum(U[i][k] * V[j][k] for k in range(h)) % 6
            if i == j:
                assert ip == 0, f"Diag mismatch at {i}: {ip}"
            else:
                assert ip in (1, 3, 4), f"Off-diag mismatch at ({i},{j}): {ip}"
    return tuple(U), tuple(V), h

def load_mv_family(N: int) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], int]:
    if N == 4:
        # Tight h(4) = 2
        M2 = [[0,1,0,1],[1,0,1,0],[0,1,0,1],[1,0,1,0]]
        M3 = [[0,1,1,0],[1,0,0,1],[1,0,0,1],[0,1,1,0]]
        return _crt_mv(M2, M3)
    elif N == 8:
        # Tight h(8) = 3 via Hamming distance on {0,1}^3
        xs = [[(i >> b) & 1 for b in range(3)] for i in range(8)]
        M2 = [[sum(xs[i][b] != xs[j][b] for b in range(3)) % 2 for j in range(8)] for i in range(8)]
        M3 = [[(sum(xs[i][b] != xs[j][b] for b in range(3)) ** 2) % 3 for j in range(8)] for i in range(8)]
        return _crt_mv(M2, M3)
    elif N == 16 or N == 64:
        raw = zlib.decompress(base64.b64decode(_MV64_B64)).decode("ascii")
        U64 = [[int(raw[a * 11 + k]) for k in range(11)] for a in range(64)]
        V64 = [[int(raw[64 * 11 + a * 11 + k]) for k in range(11)] for a in range(64)]
        if N == 64:
            for i in range(64):
                for j in range(64):
                    ip = sum(U64[i][k] * V64[j][k] for k in range(11)) % 6
                    assert (i == j and ip == 0) or (i != j and ip in (1, 3, 4))
            return tuple(tuple(r) for r in U64), tuple(tuple(r) for r in V64), 11
        else:
            # Extract tight h(16) = 6 by factoring the 16x16 inner-product submatrix mod 2 and mod 3
            IP16 = [[sum(U64[i][k] * V64[j][k] for k in range(11)) % 6 for j in range(16)] for i in range(16)]
            M2 = [[x % 2 for x in row] for row in IP16]
            M3 = [[x % 3 for x in row] for row in IP16]
            return _crt_mv(M2, M3)
    raise ValueError(f"Unsupported N={N}")

MV_CACHE = {n: load_mv_family(n) for n in (4, 8, 16, 64)}

# ============================================================================
# 2. Unwrapped Binary TreeEval Instance (2^H leaves, ZERO mod-8 wrap)
# ============================================================================

class TreeInstance:
    def __init__(self, H: int, b: int, seed: int):
        self.H = H
        self.b = b
        self.dom = 1 << b
        self.n_leaves = 1 << H
        rng = random.Random(seed)
        self.leaves = [rng.randrange(self.dom) for _ in range(self.n_leaves)]
        # Internal node tables: tables[lvl][idx][L][R] for lvl = 1..H, idx = 0..2^{H-lvl}-1
        self.tables = {}
        for lvl in range(1, H + 1):
            n_nodes = 1 << (H - lvl)
            self.tables[lvl] = [
                [[rng.randrange(self.dom) for _ in range(self.dom)] for _ in range(self.dom)]
                for _ in range(n_nodes)
            ]

    def eval_direct(self) -> int:
        cur = list(self.leaves)
        for lvl in range(1, self.H + 1):
            nxt = []
            for idx in range(len(cur) // 2):
                nxt.append(self.tables[lvl][idx][cur[2 * idx]][cur[2 * idx + 1]])
            cur = nxt
        assert len(cur) == 1
        return cur[0]

def _sha(regs: Sequence[int]) -> str:
    return hashlib.sha256(bytes(regs)).hexdigest()

@dataclass
class RunStats:
    method: str
    H: int
    b: int
    root_expected: int
    root_decoded: int
    live_ok: bool
    custody_checks: int
    custody_ok: bool
    recursive_calls: int
    cat_cells_per_lvl: int
    cat_bits_per_lvl: float
    clean_bits_per_lvl: float

# ============================================================================
# 3. Method 1: Cook-Mertz F_p Interpolation (Unwrapped Recursive Catalytic)
# ============================================================================

def _build_bivariate_poly_eval(table: List[List[int]], dom: int, p: int) -> Callable[[int, int], int]:
    # Precompute Lagrange basis denominators for {0..dom-1} mod p
    denoms = []
    for i in range(dom):
        d = 1
        for j in range(dom):
            if i != j:
                d = (d * (i - j)) % p
        denoms.append(pow(d, p - 2, p))

    def eval_poly(x: int, y: int) -> int:
        lx = []
        ly = []
        for i in range(dom):
            nx = denoms[i]
            ny = denoms[i]
            for j in range(dom):
                if i != j:
                    nx = (nx * (x - j)) % p
                    ny = (ny * (y - j)) % p
            lx.append(nx)
            ly.append(ny)
        acc = 0
        for i in range(dom):
            li = lx[i]
            if li == 0:
                continue
            row = table[i]
            s = 0
            for j in range(dom):
                s = (s + row[j] * ly[j]) % p
            acc = (acc + li * s) % p
        return acc
    return eval_poly

def run_cook_mertz(tree: TreeInstance, seed: int = 42, wrong_involution: bool = False) -> RunStats:
    p = 11 if tree.b == 2 else 17
    D = 2 * (tree.dom - 1)
    m = D + 1  # number of evaluation points t = 1..m in F_p^*
    # Precompute Lagrange weights at s = 0 for s_t = t^{-1} mod p (t = 1..m)
    s_pts = [pow(t, p - 2, p) for t in range(1, m + 1)]
    lam = []
    for i in range(m):
        num = 1
        den = 1
        for j in range(m):
            if i != j:
                num = (num * (-s_pts[j])) % p
                den = (den * (s_pts[i] - s_pts[j])) % p
        lam.append((num * pow(den, p - 2, p)) % p)

    # Precompute polynomial evaluators per node
    polys = {
        lvl: [_build_bivariate_poly_eval(tree.tables[lvl][idx], tree.dom, p) for idx in range(len(tree.tables[lvl]))]
        for lvl in range(1, tree.H + 1)
    }

    rng = random.Random(seed)
    # Allocate dirty child registers R_L[lvl], R_R[lvl] in F_p (1 cell each)
    dirty_L = {lvl: [rng.randrange(p)] for lvl in range(1, tree.H + 1)}
    dirty_R = {lvl: [rng.randrange(p)] for lvl in range(1, tree.H + 1)}

    stats = {"calls": 0, "custody_checks": 0, "custody_ok": True}

    def eval_cm(lvl: int, idx: int, delta: int, reg_out: List[int]) -> None:
        stats["calls"] += 1
        delta %= p
        if delta == 0:
            return
        if lvl == 0:
            reg_out[0] = (reg_out[0] + delta * tree.leaves[idx]) % p
            return
        RL = dirty_L[lvl]
        RR = dirty_R[lvl]
        pre_L, pre_R = _sha(RL), _sha(RR)
        poly = polys[lvl][idx]
        # Shift by +1 for t = 1..m
        for t in range(1, m + 1):
            eval_cm(lvl - 1, 2 * idx, 1, RL)
            eval_cm(lvl - 1, 2 * idx + 1, 1, RR)
            t_inv = s_pts[t - 1]
            # Wrong-involution control: use t instead of t^{-1} (keeps cycle closed => Custody PASS, Live FAIL)
            scale = t if wrong_involution else t_inv
            uL = (scale * RL[0]) % p
            uR = (scale * RR[0]) % p
            y = poly(uL, uR)
            reg_out[0] = (reg_out[0] + delta * lam[t - 1] * y) % p
        # Restore both child registers via -m mod p
        eval_cm(lvl - 1, 2 * idx, (-m) % p, RL)
        eval_cm(lvl - 1, 2 * idx + 1, (-m) % p, RR)
        stats["custody_checks"] += 2
        if _sha(RL) != pre_L or _sha(RR) != pre_R:
            stats["custody_ok"] = False

    out_reg = [0]
    eval_cm(tree.H, 0, 1, out_reg)
    expected = tree.eval_direct()
    decoded = out_reg[0]
    return RunStats(
        method="Cook-Mertz F_p",
        H=tree.H, b=tree.b,
        root_expected=expected, root_decoded=decoded,
        live_ok=(decoded == expected),
        custody_checks=stats["custody_checks"],
        custody_ok=stats["custody_ok"],
        recursive_calls=stats["calls"],
        cat_cells_per_lvl=2,
        cat_bits_per_lvl=2 * math.log2(p),
        clean_bits_per_lvl=math.log2(m),  # only loop index; zero clean value accumulator!
    )

# ============================================================================
# 4. Method 2: Monolithic HPR Z_6 (t=4, h(2^{2b}))
# ============================================================================

_Q = 7
_GAMMA = 3
_GP = tuple(pow(_GAMMA, e, _Q) for e in range(6))
_INV7 = (0,) + tuple(pow(a, -1, _Q) for a in range(1, _Q))

def run_monolithic_hpr(tree: TreeInstance, seed: int = 42, wrong_involution: bool = False) -> RunStats:
    N = tree.dom * tree.dom
    U, V, h = MV_CACHE[N]
    deltas = (1, 1, 1, 3)
    coeffs = (1, 1, 3, 3)
    rng = random.Random(seed)
    dirty = {lvl: [rng.randrange(6) for _ in range(h)] for lvl in range(1, tree.H + 1)}
    stats = {"calls": 0, "custody_checks": 0, "custody_ok": True}

    def eval_mono(lvl: int, idx: int) -> int:
        stats["calls"] += 1
        if lvl == 0:
            return tree.leaves[idx]
        xL = eval_mono(lvl - 1, 2 * idx)
        xR = eval_mono(lvl - 1, 2 * idx + 1)
        x = xL | (xR << tree.b)
        R = dirty[lvl]
        pre = _sha(R)
        table = tree.tables[lvl][idx]
        a_acc = 0
        b_acc = [0] * tree.b
        for j in range(4):
            coef = coeffs[j]
            for y in range(N):
                dot = sum(U[y][k] * R[k] for k in range(h)) % 6
                if wrong_involution:
                    dot = (-dot) % 6  # wrong character involution => Custody PASS, Live FAIL
                w = coef * _GP[dot]
                val = table[y & (tree.dom - 1)][y >> tree.b]
                a_acc += w
                for bit in range(tree.b):
                    if (val >> bit) & 1:
                        b_acc[bit] += w
            d = deltas[j]
            for k in range(h):
                R[k] = (R[k] + d * V[x][k]) % 6
        stats["custody_checks"] += 1
        if _sha(R) != pre:
            stats["custody_ok"] = False
        a_mod = a_acc % _Q
        if a_mod == 0:
            return -1
        inv = _INV7[a_mod]
        out = 0
        for bit in range(tree.b):
            bv = (b_acc[bit] % _Q) * inv % _Q
            if bv not in (0, 1):
                return -1
            out |= (bv << bit)
        return out

    decoded = eval_mono(tree.H, 0)
    expected = tree.eval_direct()
    return RunStats(
        method="Monolithic HPR Z_6 (t=4)",
        H=tree.H, b=tree.b,
        root_expected=expected, root_decoded=decoded,
        live_ok=(decoded == expected),
        custody_checks=stats["custody_checks"],
        custody_ok=stats["custody_ok"],
        recursive_calls=stats["calls"],
        cat_cells_per_lvl=h,
        cat_bits_per_lvl=h * math.log2(6),
        clean_bits_per_lvl=tree.b + math.log2(4),  # clean left-child value (b bits) + 2-bit counter
    )

# ============================================================================
# 5. Methods 3 & 4: Bivariate HPR Z_6 (Naive Product t=16 vs Optimal t=12)
# ============================================================================

def _build_naive_product_schedule() -> List[Tuple[int, int, int]]:
    # 16-step Hamiltonian (Gray) cycle on {0,1,2,3}^2 so ONLY ONE child changes per step!
    c1 = [1, 1, 3, 3]
    order = [
        (0,0),(0,1),(0,2),(0,3),
        (1,3),(1,2),(1,1),
        (2,1),(2,2),(2,3),
        (3,3),(3,2),(3,1),(3,0),
        (2,0),(1,0),
    ]
    assert len(order) == 16 and len(set(order)) == 16
    return [(a, b, (c1[a] * c1[b]) % 7) for a, b in order]

def _build_nonproduct_12_schedule() -> List[Tuple[int, int, int]]:
    # User's exact 12-term all-ones decoder ordered as a 12-step Hamiltonian cycle
    # (alternating single-axis moves: 6 left calls + 6 right calls = 12 total calls!)
    order = [
        (0,0), (0,1), (3,1), (3,4),
        (4,4), (4,5), (1,5), (1,2),
        (2,2), (2,3), (5,3), (5,0),
    ]
    expected_set = {(0,0),(0,1),(1,2),(1,5),(2,2),(2,3),(3,1),(3,4),(4,4),(4,5),(5,0),(5,3)}
    assert set(order) == expected_set
    return [(a, b, 1) for a, b in order]

def run_bivariate_hpr(
    tree: TreeInstance,
    schedule: List[Tuple[int, int, int]],
    name: str,
    seed: int = 42,
    wrong_involution: bool = False,
    corrupt_uncompute: bool = False,
) -> RunStats:
    N = tree.dom
    U, V, h = MV_CACHE[N]
    t = len(schedule)
    # Precompute closed-cycle deltas starting and ending at (0, 0)
    # Step j moves from cur -> (a_j, b_j), evaluates, then final restore moves (a_{t-1}, b_{t-1}) -> (0, 0)
    steps = []
    cur_a, cur_b = 0, 0
    for a, b, c in schedule:
        steps.append(((a - cur_a) % 6, (b - cur_b) % 6, c))
        cur_a, cur_b = a, b
    restore_a = (-cur_a) % 6
    restore_b = (-cur_b) % 6

    rng = random.Random(seed)
    dirty_L = {lvl: [rng.randrange(6) for _ in range(h)] for lvl in range(1, tree.H + 1)}
    dirty_R = {lvl: [rng.randrange(6) for _ in range(h)] for lvl in range(1, tree.H + 1)}

    stats = {"calls": 0, "custody_checks": 0, "custody_ok": True}

    def eval_biv(lvl: int, idx: int, delta: int, reg_out: List[int]) -> int:
        stats["calls"] += 1
        delta %= 6
        if delta == 0 and reg_out is not None:
            return -1
        if lvl == 0:
            val = tree.leaves[idx]
            if reg_out is not None:
                v_vec = V[val]
                for k in range(h):
                    reg_out[k] = (reg_out[k] + delta * v_vec[k]) % 6
            return val

        RL = dirty_L[lvl]
        RR = dirty_R[lvl]
        pre_L, pre_R = _sha(RL), _sha(RR)
        table = tree.tables[lvl][idx]

        a_acc = 0
        b_acc = [0] * tree.b

        for da, db, coef in steps:
            if da != 0:
                eval_biv(lvl - 1, 2 * idx, da, RL)
            if db != 0:
                eval_biv(lvl - 1, 2 * idx + 1, db, RR)
            # Causal character readout from LIVE mutated dirty registers RL and RR
            gL = [_GP[sum(U[y][k] * RL[k] for k in range(h)) % 6] for y in range(N)]
            if wrong_involution:
                # Wrong-involution negative control: conjugate R_R character (dot -> -dot mod 6)
                # Keeps RL, RR cycle completely closed => Custody PASSES 100%, Live FAILS!
                gR = [_GP[(-sum(U[y][k] * RR[k] for k in range(h))) % 6] for y in range(N)]
            else:
                gR = [_GP[sum(U[y][k] * RR[k] for k in range(h)) % 6] for y in range(N)]

            for yL in range(N):
                c_gL = coef * gL[yL]
                row = table[yL]
                for yR in range(N):
                    w = c_gL * gR[yR]
                    val = row[yR]
                    a_acc += w
                    for bit in range(tree.b):
                        if (val >> bit) & 1:
                            b_acc[bit] += w

        # Restore BOTH child registers bit-exactly to initial dirty state
        if not corrupt_uncompute:
            if restore_a != 0:
                eval_biv(lvl - 1, 2 * idx, restore_a, RL)
            if restore_b != 0:
                eval_biv(lvl - 1, 2 * idx + 1, restore_b, RR)

        stats["custody_checks"] += 2
        if _sha(RL) != pre_L or _sha(RR) != pre_R:
            stats["custody_ok"] = False

        a_mod = a_acc % _Q
        if a_mod == 0:
            return -1
        inv = _INV7[a_mod]
        out = 0
        for bit in range(tree.b):
            bv = (b_acc[bit] % _Q) * inv % _Q
            if bv not in (0, 1):
                return -1
            out |= (bv << bit)

        if reg_out is not None:
            v_vec = V[out]
            for k in range(h):
                reg_out[k] = (reg_out[k] + delta * v_vec[k]) % 6
        return out

    decoded = eval_biv(tree.H, 0, 1, None)
    expected = tree.eval_direct()
    return RunStats(
        method=name,
        H=tree.H, b=tree.b,
        root_expected=expected, root_decoded=decoded,
        live_ok=(decoded == expected),
        custody_checks=stats["custody_checks"],
        custody_ok=stats["custody_ok"],
        recursive_calls=stats["calls"],
        cat_cells_per_lvl=2 * h,
        cat_bits_per_lvl=2 * h * math.log2(6),
        clean_bits_per_lvl=math.log2(t) + (tree.b + 1) * math.log2(7),
    )

# ============================================================================
# 6. Full Benchmark & Control Suite (H = 1..4, b = 2, 3)
# ============================================================================

def main():
    sched_prod = _build_naive_product_schedule()
    sched_opt = _build_nonproduct_12_schedule()

    print("=== VERIFIED Z_6 MATCHING-VECTOR DIMENSIONS ===")
    for n in (4, 8, 16, 64):
        print(f"  N={n:2d}: h({n}) = {MV_CACHE[n][2]} Z_6 cells ({MV_CACHE[n][2]*math.log2(6):.2f} bits)")

    print("\n=== UNWRAPPED RECURSIVE CATALYTIC TREEEVAL(H, b) BENCHMARK (H=1..4, b=2,3) ===")
    header = f"{'Method':<34} | {'H':>1} | {'b':>1} | {'Live':>4} | {'Custody':>12} | {'RecCalls':>8} | {'CatCells/L':>10} | {'CatBits/L':>9} | {'CleanBits/L':>11}"
    print(header)
    print("-" * len(header))

    all_pass = True
    for b in (2, 3):
        for H in (1, 2, 3, 4):
            tree = TreeInstance(H=H, b=b, seed=1000 * b + 100 * H + 7)
            results = [
                run_cook_mertz(tree, seed=17 + H + b),
                run_monolithic_hpr(tree, seed=17 + H + b),
                run_bivariate_hpr(tree, sched_prod, "Naive Product Biv HPR (t=16)", seed=17 + H + b),
                run_bivariate_hpr(tree, sched_opt,  "Non-Product Biv HPR (t=12)",   seed=17 + H + b),
            ]
            for r in results:
                ok = r.live_ok and r.custody_ok
                all_pass = all_pass and ok
                cust_str = f"{'PASS' if r.custody_ok else 'FAIL'} ({r.custody_checks})"
                print(
                    f"{r.method:<34} | {r.H:>1} | {r.b:>1} | {'PASS' if r.live_ok else 'FAIL':>4} | "
                    f"{cust_str:>12} | {r.recursive_calls:>8} | {r.cat_cells_per_lvl:>10} | "
                    f"{r.cat_bits_per_lvl:>9.2f} | {r.clean_bits_per_lvl:>11.2f}"
                )
        print("-" * len(header))

    assert all_pass, "One or more primary benchmarks failed!"
    print("\nALL 32 PRIMARY UNWRAPPED BENCHMARKS (H=1..4, b=2,3 x 4 methods): 100% LIVE + 100% CUSTODY PASS!")

    # Multi-trial randomized Live + Custody verification on Non-Product Biv HPR (t=12)
    print("\n=== MULTI-TRIAL RANDOMIZED VERIFICATION (20 trees x b=2,3 at H=2,3) ===")
    for b in (2, 3):
        for H in (2, 3):
            live_passes = 0
            cust_passes = 0
            total_checks = 0
            for trial in range(20):
                t_inst = TreeInstance(H=H, b=b, seed=5000 + 100 * b + 10 * H + trial)
                r = run_bivariate_hpr(t_inst, sched_opt, "Non-Product Biv HPR (t=12)", seed=9000 + trial)
                live_passes += int(r.live_ok)
                cust_passes += int(r.custody_ok)
                total_checks += r.custody_checks
            print(f"  b={b}, H={H}: Live {live_passes}/20, Custody {cust_passes}/20 ({total_checks} SHA-256 checks)")
            assert live_passes == 20 and cust_passes == 20

    # Negative Control 1: Wrong-Involution (MUST pass Custody, MUST fail Live)
    print("\n=== NEGATIVE CONTROL 1: WRONG-INVOLUTION (EXPECT CUSTODY=PASS, LIVE=FAIL) ===")
    for b in (2, 3):
        cust_pass_cnt = 0
        live_fail_cnt = 0
        for trial in range(20):
            t_inst = TreeInstance(H=2, b=b, seed=7000 + 100 * b + trial)
            r = run_bivariate_hpr(t_inst, sched_opt, "Non-Product Biv HPR (wrong-inv)", seed=8000 + trial, wrong_involution=True)
            cust_pass_cnt += int(r.custody_ok)
            live_fail_cnt += int(not r.live_ok)
        print(f"  Non-Product t=12 (b={b}, H=2, 20 trials): Custody PASS={cust_pass_cnt}/20, Live FAIL={live_fail_cnt}/20")
        assert cust_pass_cnt == 20 and live_fail_cnt > 0

    # Negative Control 2: Corrupt-Uncompute (MUST fail Custody)
    print("\n=== NEGATIVE CONTROL 2: CORRUPT-UNCOMPUTE (EXPECT CUSTODY=FAIL) ===")
    t_inst = TreeInstance(H=2, b=3, seed=7777)
    r_corrupt = run_bivariate_hpr(t_inst, sched_opt, "Non-Product Biv HPR (corrupt)", seed=8888, corrupt_uncompute=True)
    print(f"  Non-Product t=12 (b=3, H=2, omitted final restore): Custody={'PASS' if r_corrupt.custody_ok else 'FAIL'} (caught!)")
    assert not r_corrupt.custody_ok

if __name__ == "__main__":
    main()
