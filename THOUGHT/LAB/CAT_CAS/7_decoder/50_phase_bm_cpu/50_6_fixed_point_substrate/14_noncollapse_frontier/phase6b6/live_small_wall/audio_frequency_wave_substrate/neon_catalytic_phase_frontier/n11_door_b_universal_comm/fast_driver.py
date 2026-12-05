#!/usr/bin/env python3
"""
Stage N11-B: Fast C+OpenMP Wrapper & Symmetric-Basis Decomposer (`fast_driver.py`)

Wraps `fast_universal_comm.so` via ctypes, computes exact Q-bases of W(b), W_triv(b),
W_eff(b), and exact parity-decomposed symmetric bases (for symmetric paths b_{t-1-k}=-b_k),
and runs verified 3-prime 61-bit Crandall augmented-rank tests at C+OpenMP speed.
"""

import ctypes
import math
import pathlib
import random
import time

import flint
import universal_comm_exact as uc

HERE = pathlib.Path(__file__).resolve().parent
LIB = ctypes.CDLL(str(HERE / "fast_universal_comm.so"))
LIB.eval_universal_modp.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int64),
]
LIB.eval_universal_modp.restype = ctypes.c_int

# Verified 61-bit Crandall primes p = 2^61 - c
CRANDALL_CS = [1, 31, 45]


def is_symmetric_path(b_path):
    t = len(b_path)
    for k in range(t):
        kr = t - 1 - k
        if [x + y for x, y in zip(b_path[k], b_path[kr])] != [0] * len(b_path[0]):
            return False
    return True


def decompose_symmetric_quotient(b_path, k1, Winfo):
    """
    Given a symmetric path (b_{t-1-k} = -b_k) and Winfo from compute_W_and_quotient,
    decompose BOTH W(b) and W_triv(b) into reversal-even (H_{t-1-k} = +H_k -> sgn_v = -1)
    and reversal-odd (H_{t-1-k} = -H_k -> sgn_v = +1) eigenspaces, then take exact
    complements W_+ / W_{triv,+} and W_- / W_{triv,-} to produce a canonical
    reversal-invariant integer basis of W_eff(b) of dimension d_eff!
    Returns (H_sym_list, sgn_v_list).
    """
    assert is_symmetric_path(b_path)
    t = len(b_path)
    q1 = k1 * (k1 + 1) // 2

    def rev_vec(v):
        out = [0] * (t * q1)
        for k in range(t):
            kr = t - 1 - k
            out[k * q1 : (k + 1) * q1] = v[kr * q1 : (kr + 1) * q1]
        return out

    def split_vecs(vecs):
        ev, od = [], []
        for v in vecs:
            rv = rev_vec(v)
            e = [v[i] + rv[i] for i in range(t * q1)]
            o = [v[i] - rv[i] for i in range(t * q1)]
            if any(e):
                ev.append(uc.primitive_int_vec(e))
            if any(o):
                od.append(uc.primitive_int_vec(o))
        return ev, od

    def quotient_complement(triv_vecs, full_vecs):
        if not full_vecs:
            return []
        all_v = triv_vecs + full_vecs
        n_tr = len(triv_vecs)
        M = flint.fmpz_mat([[all_v[j][i] for j in range(len(all_v))] for i in range(t * q1)])
        R, _, rk = M.rref()
        pivs = []
        for i in range(rk):
            for j in range(len(all_v)):
                if int(R[i, j]) != 0:
                    pivs.append(j)
                    break
        return [all_v[j] for j in pivs if j >= n_tr]

    tr_ev, tr_od = split_vecs(Winfo["W_triv_basis"])
    w_ev, w_od = split_vecs(Winfo["W_basis"])
    eff_ev = quotient_complement(tr_ev, w_ev)
    eff_od = quotient_complement(tr_od, w_od)
    assert len(eff_ev) + len(eff_od) == Winfo["dim_W_eff"], (
        f"Symmetric quotient mismatch: {len(eff_ev)} + {len(eff_od)} != {Winfo['dim_W_eff']}"
    )
    return eff_ev + eff_od, ([-1] * len(eff_ev)) + ([+1] * len(eff_od))


def build_Q_flat_vectors(b_path, k1, H_basis, E_list, q2, mid_gauge=False):
    """
    Build Q_vecs[a][k][r] for a=0..d-1, k=0..t-1, r=0..q2-1 as exact Python ints.
    If mid_gauge=False: Q_k = sum_{j < k} H_j(y_j).
    If mid_gauge=True : Q_mid_k = 2 * sum_{j < k} H_j(y_j) + H_k(y_k).
    Verifies exact closure sum_j H_j(y_j) == 0.
    """
    t = len(b_path)
    q1 = k1 * (k1 + 1) // 2
    d = len(H_basis)
    Q_vecs = []
    for a in range(d):
        Hvec = H_basis[a]
        Q_a = []
        acc = [0] * q2
        for k in range(t):
            Ek = E_list[k]
            hk = Hvec[k * q1 : (k + 1) * q1]
            cur_H = [0] * q2
            for r in range(q2):
                s = 0
                for c in range(q1):
                    if hk[c]:
                        s += Ek[r][c] * hk[c]
                cur_H[r] = s
            if mid_gauge:
                Q_a.append([2 * acc[r] + cur_H[r] for r in range(q2)])
            else:
                Q_a.append(list(acc))
            for r in range(q2):
                acc[r] += cur_H[r]
        assert all(v == 0 for v in acc), f"Basis {a} failed exact closure!"
        Q_vecs.append(Q_a)
    return Q_vecs


def fast_eval_modp(b_path, k1, H_basis, N, sym_mode=False, sgn_v=None, crandall_cs=None):
    """
    Run fast C+OpenMP exact augmented-rank test across 3 verified 61-bit Crandall primes.
    Returns dict with nrow, ncol, rank_A, rank_aug, solvable, elapsed, primes.
    """
    t0 = time.time()
    if crandall_cs is None:
        crandall_cs = CRANDALL_CS
    t = len(b_path)
    d = len(H_basis)
    q2_pairs = uc.quad_pairs(k1 + 1)
    q2 = len(q2_pairs)

    if sym_mode:
        assert is_symmetric_path(b_path) and sgn_v is not None and len(sgn_v) == d
        b_use = [list(v) for v in b_path]
        E_use = [uc.build_y_quad_expansion(b_use[k], k1)[0] for k in range(t)]
        Q_vecs = build_Q_flat_vectors(b_use, k1, H_basis, E_use, q2, mid_gauge=True)
        elim_k0 = 0
        sgn_arr = (ctypes.c_int32 * max(1, d))(*([int(x) for x in sgn_v] if d > 0 else [1]))
    else:
        b0 = b_path[0]
        b_use = [[b_path[k][j] - b0[j] for j in range(k1)] for k in range(t)]
        E_use = [uc.build_y_quad_expansion(b_use[k], k1)[0] for k in range(t)]
        Q_vecs = build_Q_flat_vectors(b_use, k1, H_basis, E_use, q2, mid_gauge=False)
        elim_k0 = 1
        sgn_arr = (ctypes.c_int32 * max(1, d))(*([1] * max(1, d)))

    q2_flat = (ctypes.c_int32 * (2 * q2))(*[x for pair in q2_pairs for x in pair])
    out_info = (ctypes.c_int64 * 5)()

    prime_res = []
    for c_mod in crandall_cs:
        p = (1 << 61) - c_mod
        b_flat_vals = [int(b_use[k][i]) % p for k in range(t) for i in range(k1)]
        b_arr = (ctypes.c_int64 * (t * k1))(*b_flat_vals)
        if d > 0:
            Q_flat_vals = [int(Q_vecs[a][k][r]) % p for a in range(d) for k in range(t) for r in range(q2)]
            Q_arr = (ctypes.c_int64 * (d * t * q2))(*Q_flat_vals)
        else:
            Q_arr = (ctypes.c_int64 * 1)(0)

        rc = LIB.eval_universal_modp(
            t, k1, d, N, b_arr, q2_flat, q2, Q_arr,
            elim_k0, 1 if sym_mode else 0, sgn_arr, ctypes.c_uint64(c_mod), out_info
        )
        assert rc == 0, f"C eval_universal_modp returned error code {rc}"
        prime_res.append({
            "p": p,
            "nrow": int(out_info[0]),
            "ncol": int(out_info[1]),
            "rank_A": int(out_info[2]),
            "rank_aug": int(out_info[3]),
            "solvable": bool(out_info[4]),
        })

    assert len(set(r["solvable"] for r in prime_res)) == 1, f"Prime mismatch: {prime_res}"
    return {
        "nrow": prime_res[0]["nrow"],
        "ncol": prime_res[0]["ncol"],
        "rank_A": prime_res[0]["rank_A"],
        "rank_aug": prime_res[0]["rank_aug"],
        "solvable": prime_res[0]["solvable"],
        "elapsed": time.time() - t0,
        "primes": prime_res,
    }


def self_test():
    print("=== Self-test: bit-exact comparison C+OpenMP vs Python/FLINT ===", flush=True)
    tests = [
        ("t4_k1=1_sym_N5", [[-2],[-1],[1],[2]], 1, 5, True),
        ("t4_k1=1_sym_N6", [[-2],[-1],[1],[2]], 1, 6, True),
        ("t5_k1=1_sym_N7", [[-2],[-1],[0],[1],[2]], 1, 7, True),
        ("t5_k1=1_sym_N8", [[-2],[-1],[0],[1],[2]], 1, 8, True),
        ("t6_k1=1_sym_N13", [[-3],[-2],[-1],[1],[2],[3]], 1, 13, True),
        ("t6_k1=1_sym_N14", [[-3],[-2],[-1],[1],[2],[3]], 1, 14, True),
        ("t5_k1=2_sym_N10", [[-2,-1],[-1,2],[0,0],[1,-2],[2,1]], 2, 10, True),
        ("t5_k1=2_sym_N11", [[-2,-1],[-1,2],[0,0],[1,-2],[2,1]], 2, 11, True),
        ("t5_k1=2_gen_N10", [[0,0],[1,3],[4,-2],[-3,5],[7,1]], 2, 10, False),
    ]
    for label, bp, k1, N, try_sym in tests:
        W = uc.compute_W_and_quotient(bp, k1)
        H = W["W_eff_basis"]
        sd = uc.build_exact_monomial_system(bp, k1, H, W["E_list"], W["q2_pairs"], N)
        rp = uc.check_augmented_rank_modp(sd)
        rc = fast_eval_modp(bp, k1, H, N, sym_mode=False)
        assert (rp["nrow"], rp["ncol"], rp["rank_A"], rp["rank_aug"], rp["solvable"]) == (
            rc["nrow"], rc["ncol"], rc["rank_A"], rc["rank_aug"], rc["solvable"]
        ), f"General mismatch on {label}: py={rp} vs c={rc}"
        sym_str = ""
        if try_sym:
            Hs, sgns = decompose_symmetric_quotient(bp, k1, W)
            rs = fast_eval_modp(bp, k1, Hs, N, sym_mode=True, sgn_v=sgns)
            assert rs["solvable"] == rp["solvable"], f"Sym mismatch on {label}: py={rp} vs sym={rs}"
            sym_str = f" | sym={rs['nrow']}x{rs['ncol']} rk={rs['rank_A']}/{rs['rank_aug']} ({rs['elapsed']:.3f}s)"
        print(f"  [OK] {label}: gen={rc['nrow']}x{rc['ncol']} rk={rc['rank_A']}/{rc['rank_aug']} "
              f"SOL={rc['solvable']} ({rc['elapsed']:.3f}s){sym_str}", flush=True)
    print("SELF-TEST PASSED 100%!", flush=True)


if __name__ == "__main__":
    self_test()
