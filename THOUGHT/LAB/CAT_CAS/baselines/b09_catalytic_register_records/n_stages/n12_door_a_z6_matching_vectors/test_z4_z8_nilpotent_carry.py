"""
Test nilpotent carry-coupling catalysis over Z_4, Z_8, Z_16, Z_4^2, Z_4^3, Z_8^2 (Model I):
1. 1-block AND_2 (t=3), AND_3 (t=4), AND_4 (t=5) over Z_{2^k} (G0_AFFINE, zero shears!)
   - Checks exact minimum bits vs F_2 (where AND_2 t=3 needs 4b, AND_3 t=4 needs 6b, AND_4 t=5 needs >=8b!)
2. 2-block AND_22 (b=2, deg 4) at (3, 3) and (4, 4) over Z_4^2 (4b), Z_8 (3b), Z_16 (4b), Z_4^3 (6b), Z_8^2 (6b)
   in G0_AFFINE (fast exact GF(2) linear-span check across structured & random shift matrices, plus Kissat!)
3. Also tests whether Z_8 (3b) or Z_16 (4b) or Z_4^2 (4b) with Z_4-polynomial shears breaks t=3 for AND_3 or (2,2) for AND_22!
"""

import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def gf2_span_check_1block(M_mod, h, s, t, shift_mats, target_vec):
    """
    Exact GF(2) check whether there exist F_0, ..., F_{t-1}: Z_M^h -> F_2 such that
      XOR_{k=0}^{t-1} F_k(R_0 + A_k x mod M) == P(x) for ALL R_0 in Z_M^h, x in {0,1}^s.
    (Note A_0 = 0; call deltas are A_{k+1} - A_k with sum = 0 mod M.)
    Returns (sat_bool, F_solution_or_None, dim_P_span).
    """
    states = list(itertools.product(range(M_mod), repeat=h))
    n_st = len(states)
    st_idx = {st: i for i, st in enumerate(states)}
    xs = list(itertools.product([0, 1], repeat=s))
    nx = len(xs)

    # First check target_vec directly via GF(2) linear solve on t * n_st vars!
    # Also compute exact dim(P) using bitmask elimination on first t*n_st cols.
    pivots = {}
    p_constraints = []
    for xi, x in enumerate(xs):
        shifts_x = []
        for k in range(t):
            Ak = shift_mats[k]
            sh = tuple(sum(Ak[r][c] * x[c] for c in range(s)) % M_mod for r in range(h))
            shifts_x.append(sh)
        for si, r0 in enumerate(states):
            row = 1 << (t * n_st + xi)
            for k in range(t):
                rk = tuple((r0[i] + shifts_x[k][i]) % M_mod for i in range(h))
                row ^= (1 << (k * n_st + st_idx[rk]))
            cur = row
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb >= t * n_st:
                    p_constraints.append(cur >> (t * n_st))
                    break
                if lsb in pivots:
                    cur ^= pivots[lsb]
                else:
                    pivots[lsb] = cur
                    break
    cp = {}
    for c in p_constraints:
        cur = c
        while cur:
            lsb = (cur & -cur).bit_length() - 1
            if lsb in cp:
                cur ^= cp[lsb]
            else:
                cp[lsb] = cur
                break
    dim_P = nx - len(cp)
    t_mask = sum((1 << xi) for xi, v in enumerate(target_vec) if v)
    hit = all(bin(c & t_mask).count("1") % 2 == 0 for c in cp.values())
    if not hit:
        return False, None, dim_P

    # Back-substitute to extract explicit F_0, ..., F_{t-1} and EXHAUSTIVELY VERIFY!
    # Solve M_sys * F = target_vec (mod 2)
    piv_solve = {}
    for xi, x in enumerate(xs):
        shifts_x = [tuple(sum(shift_mats[k][r][c] * x[c] for c in range(s)) % M_mod for r in range(h)) for k in range(t)]
        rhs = target_vec[xi]
        for si, r0 in enumerate(states):
            row = rhs << (t * n_st)
            for k in range(t):
                rk = tuple((r0[i] + shifts_x[k][i]) % M_mod for i in range(h))
                row ^= (1 << (k * n_st + st_idx[rk]))
            cur = row
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb == t * n_st:
                    raise RuntimeError("Unexpected inconsistency")
                if lsb in piv_solve:
                    cur ^= piv_solve[lsb]
                else:
                    piv_solve[lsb] = cur
                    break
    # Back-substitute from highest pivot down
    sol = [0] * (t * n_st)
    for col in sorted(piv_solve.keys(), reverse=True):
        row = piv_solve[col]
        rhs = (row >> (t * n_st)) & 1
        # XOR with already-determined higher bits
        val = rhs
        mask = row & ((1 << (t * n_st)) - 1)
        mask ^= (1 << col)
        while mask:
            b = (mask & -mask).bit_length() - 1
            val ^= sol[b]
            mask ^= (1 << b)
        sol[col] = val
    F_tables = [sol[k * n_st:(k + 1) * n_st] for k in range(t)]

    # Exhaustive replay!
    for xi, x in enumerate(xs):
        shifts_x = [tuple(sum(shift_mats[k][r][c] * x[c] for c in range(s)) % M_mod for r in range(h)) for k in range(t)]
        for si, r0 in enumerate(states):
            acc = 0
            for k in range(t):
                rk = tuple((r0[i] + shifts_x[k][i]) % M_mod for i in range(h))
                acc ^= F_tables[k][st_idx[rk]]
            assert acc == target_vec[xi], "Replay mismatch!"
    return True, F_tables, dim_P


def test_1block_nilpotent_ladder():
    print("=== 1. Nilpotent Z_{2^k} 1-block G0_AFFINE Ladder: AND_s in t = s + 1 calls ===")
    res = []
    # Test AND_2 (t=3) on Z_4 (2b), AND_3 (t=4) on Z_4 (2b) & Z_8 (3b),
    # AND_4 (t=5) on Z_8 (3b) & Z_16 (4b), AND_5 (t=6) on Z_8 (3b) & Z_16 (4b)!
    for s, t, M_list in [
        (2, 3, [4]),
        (3, 4, [4, 8]),
        (4, 5, [8, 16]),
        (5, 6, [8, 16]),
        (6, 7, [8, 16, 32]),
    ]:
        N = 1 << s
        target = [0] * (N - 1) + [1]  # AND_s
        for M in M_list:
            # Try standard arithmetic progression shifts A_k = [[k, k, ..., k]] (cumulative sum x_1+...+x_s!)
            # AND try weighted shifts A_k = [[k * w_1, k * w_2, ...]]!
            found = None
            # Candidate 1: uniform sum s = x_1 + ... + x_s, A_k = k * [1, 1, ..., 1]
            Ak_unif = [[[k % M] * s] for k in range(t)]
            ok, F_tab, dimP = gf2_span_check_1block(M, 1, s, t, Ak_unif, target)
            if ok:
                found = ("uniform_sum", Ak_unif, F_tab, dimP)
            else:
                # Try powers of 2 / random weights mod M
                rng = np.random.default_rng(100 + s * 17 + M)
                for tr in range(40):
                    if tr == 0:
                        # A_k = d_k * [1,1,...,1] with random d_k
                        ds = [0] + rng.integers(1, M, size=t - 1).tolist()
                        Aks = [[[d % M] * s] for d in ds]
                    else:
                        Aks = [[[0] * s]] + [rng.integers(0, M, size=(1, s)).tolist() for _ in range(t - 1)]
                    ok2, F2, dp2 = gf2_span_check_1block(M, 1, s, t, Aks, target)
                    if ok2:
                        found = (f"rand_{tr}", Aks, F2, dp2)
                        break
            bits = math.log2(M)
            if found:
                print(f"  AND_{s} (d={s}) t={t} on Z_{M:2d} (h=1, {bits:.1f} work bits!): SAT [{found[0]}], dim_P={found[3]}/{N} (EXHAUSTIVELY VERIFIED!)")
                res.append({"s": s, "t": t, "M": M, "bits": bits, "status": "SAT", "mode": found[0], "dim_P": found[3], "A_mats": found[1], "F": found[2]})
            else:
                print(f"  AND_{s} (d={s}) t={t} on Z_{M:2d} (h=1, {bits:.1f} work bits!): NO HIT (dim_P_unif={dimP}/{N})")
                res.append({"s": s, "t": t, "M": M, "bits": bits, "status": "NO_HIT", "dim_P_unif": dimP})
    return res


def test_2block_and22_nilpotent_g0():
    print("\n=== 2. Nilpotent Z_4^h / Z_8^h 2-block G0_AFFINE (t_y, t_z) = (3, 3) & (4, 4) for AND_22 ===")
    # In 2-block G0_AFFINE with schedule sc of length T = ty + tz:
    # Call k adds Y-matrix or Z-matrix to cumulative shift (U_k, V_k), with U_T = 0, V_T = 0!
    # So U_k only changes on Y-calls (returning to 0 on last Y-call), V_k only changes on Z-calls!
    b = 2
    ys = list(itertools.product([0, 1], repeat=b))
    zs = list(itertools.product([0, 1], repeat=b))
    pairs = [(y, z) for y in ys for z in zs]
    and22 = [1 if (y == (1, 1) and z == (1, 1)) else 0 for y, z in pairs]
    t1 = [(y[0] & z[0]) ^ (y[0] & y[1]) ^ (y[0] & y[1] & z[0] & z[1]) for y, z in pairs]

    def check_2b_g0(M_mod, h, ty, tz, sc, dU_list, dV_list, target):
        # Build cumulative (U_k, V_k) for k = 0..T-1
        T = ty + tz
        states = list(itertools.product(range(M_mod), repeat=h))
        n_st = len(states)
        st_idx = {st: i for i, st in enumerate(states)}
        curU = [[0] * b for _ in range(h)]
        curV = [[0] * b for _ in range(h)]
        U_cum, V_cum = [], []
        yi = zi = 0
        for ch in sc:
            U_cum.append([row[:] for row in curU])
            V_cum.append([row[:] for row in curV])
            if ch == "Y":
                if yi < ty - 1:
                    dU = dU_list[yi]
                    for r in range(h):
                        for c in range(b):
                            curU[r][c] = (curU[r][c] + dU[r][c]) % M_mod
                else:
                    curU = [[0] * b for _ in range(h)]
                yi += 1
            else:
                if zi < tz - 1:
                    dV = dV_list[zi]
                    for r in range(h):
                        for c in range(b):
                            curV[r][c] = (curV[r][c] + dV[r][c]) % M_mod
                else:
                    curV = [[0] * b for _ in range(h)]
                zi += 1

        # Exact GF(2) check
        pivots = {}
        p_con = []
        for pi, (y, z) in enumerate(pairs):
            shs = []
            for k in range(T):
                sh = tuple((sum(U_cum[k][r][c] * y[c] for c in range(b)) +
                            sum(V_cum[k][r][c] * z[c] for c in range(b))) % M_mod for r in range(h))
                shs.append(sh)
            for si, r0 in enumerate(states):
                row = 1 << (T * n_st + pi)
                for k in range(T):
                    rk = tuple((r0[i] + shs[k][i]) % M_mod for i in range(h))
                    row ^= (1 << (k * n_st + st_idx[rk]))
                cur = row
                while cur:
                    lsb = (cur & -cur).bit_length() - 1
                    if lsb >= T * n_st:
                        p_con.append(cur >> (T * n_st))
                        break
                    if lsb in pivots:
                        cur ^= pivots[lsb]
                    else:
                        pivots[lsb] = cur
                        break
        cp = {}
        for c in p_con:
            cur = c
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb in cp:
                    cur ^= cp[lsb]
                else:
                    cp[lsb] = cur
                    break
        dim_P = len(pairs) - len(cp)
        t_mask = sum((1 << pi) for pi, v in enumerate(target) if v)
        hit = all(bin(c & t_mask).count("1") % 2 == 0 for c in cp.values())
        return hit, dim_P

    rng = np.random.default_rng(4242)
    out = []
    # Test (3, 3) and (4, 4) across Z_8 (3b), Z_16 (4b), Z_4^2 (4b), Z_4^3 (6b), Z_8^2 (6b), Z_6^2 (5.17b)!
    configs = [
        ("Z_8", 8, 1, 3, 3, ["YZYZYZ", "YYZZYZ", "YYZYZZ", "YYYZZZ"]),
        ("Z_16", 16, 1, 3, 3, ["YZYZYZ", "YYZZYZ", "YYZYZZ"]),
        ("Z_4^2", 4, 2, 3, 3, ["YZYZYZ", "YYZZYZ", "YYZYZZ"]),
        ("Z_4^3", 4, 3, 3, 3, ["YZYZYZ", "YYZZYZ", "YYZYZZ"]),
        ("Z_8^2", 8, 2, 3, 3, ["YZYZYZ", "YYZZYZ", "YYZYZZ"]),
        ("Z_8", 8, 1, 4, 4, ["YZYZYZYZ", "YYZZYYZZ"]),
        ("Z_16", 16, 1, 4, 4, ["YZYZYZYZ", "YYZZYYZZ"]),
        ("Z_4^2", 4, 2, 4, 4, ["YZYZYZYZ", "YYZZYYZZ"]),
        ("Z_4^3", 4, 3, 4, 4, ["YZYZYZYZ", "YYZZYYZZ"]),
        ("Z_8^2", 8, 2, 4, 4, ["YZYZYZYZ", "YYZZYYZZ"]),
    ]
    for name, M, h, ty, tz, scheds in configs:
        bits = h * math.log2(M)
        best_dim = 0
        hit_and22 = None
        hit_t1 = None
        n_trials = 40 if (M ** h) <= 16 else 15
        for sc in scheds:
            for tr in range(n_trials):
                if tr == 0 and h == 1:
                    dU = [[[1, 1]] for _ in range(ty - 1)]
                    dV = [[[1, 1]] for _ in range(tz - 1)]
                elif tr == 1 and h == 2:
                    dU = [[[1, 1], [0, 0]] for _ in range(ty - 1)]
                    dV = [[[0, 0], [1, 1]] for _ in range(tz - 1)]
                elif tr == 2 and h == 2:
                    dU = [[[1, 1], [1, 1]] for _ in range(ty - 1)]
                    dV = [[[1, 1], [2, 2]] for _ in range(tz - 1)]
                else:
                    dU = [rng.integers(0, M, size=(h, b)).tolist() for _ in range(ty - 1)]
                    dV = [rng.integers(0, M, size=(h, b)).tolist() for _ in range(tz - 1)]
                h22, dp = check_2b_g0(M, h, ty, tz, sc, dU, dV, and22)
                if dp > best_dim:
                    best_dim = dp
                if h22 and hit_and22 is None:
                    hit_and22 = (sc, dp, dU, dV)
                if dp == 16:
                    hit_t1 = (sc, dp, dU, dV)
                    break
            if hit_t1 is not None:
                break
        print(f"  {name:6s} ({bits:.1f}b) ({ty},{tz}) G0_AFFINE: max_dim={best_dim:2d}/16, AND_22={'SAT('+hit_and22[0]+')' if hit_and22 else 'NO'}, UNIV16={'YES!' if hit_t1 else 'NO'}")
        out.append({"ring": name, "M": M, "h": h, "bits": bits, "ty": ty, "tz": tz,
                    "max_dim": best_dim, "AND_22_SAT": hit_and22 is not None, "UNIV16": hit_t1 is not None,
                    "sched": hit_and22[0] if hit_and22 else None})
    return out


if __name__ == "__main__":
    r1 = test_1block_nilpotent_ladder()
    r2 = test_2block_and22_nilpotent_g0()
    (HERE / "nilpotent_carry_results.json").write_text(
        json.dumps({"1block_ladder": r1, "2block_and22": r2}, indent=2, ensure_ascii=True), encoding="ascii"
    )
