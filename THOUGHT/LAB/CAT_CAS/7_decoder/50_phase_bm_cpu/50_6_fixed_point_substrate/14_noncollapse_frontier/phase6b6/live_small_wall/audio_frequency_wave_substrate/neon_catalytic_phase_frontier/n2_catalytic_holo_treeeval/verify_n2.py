#!/usr/bin/env python3
"""
Stage N2 Independent Python Reference Verifier.
Independently regenerates every tree, truth table, algebraic gate, leaf matrix,
and SHA-256 dirty tape from scratch in pure Python, verifies bit-exact parity
on all root outputs and SHA-256 digests from n2_raw_results.json, runs an
independent pure-Python implementation of both catalytic algorithms, and writes
the unified verified evidence_n2.json.
"""

import hashlib
import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path

MASK64 = 0xFFFFFFFFFFFFFFFF
P_MAIN = 998244353
G_MAIN = 3
P_EXACT = 997947721
G_EXACT = 61


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def sha256_fill_fp(count: int, p: int, seed: int) -> list[int]:
    limit = (0x100000000 // p) * p
    out = []
    ctr = 0
    while len(out) < count:
        dig = hashlib.sha256(struct.pack("<QQ", seed & MASK64, ctr)).digest()
        ctr += 1
        for val in struct.unpack("<8I", dig):
            if val < limit:
                out.append(val % p)
                if len(out) == count:
                    break
    return out


def dirty_sha256_hex(words: list[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()


def nonzero_fp(hval: int, p: int) -> int:
    return 1 + (hval % (p - 1))


def primitive_mth_root(M: int, p: int, g: int) -> int:
    assert (p - 1) % M == 0
    w = pow(g, (p - 1) // M, p)
    assert pow(w, M, p) == 1
    for k in range(1, M):
        assert pow(w, k, p) != 1
    return w


# ---------------------------------------------------------------------------
# Independent Pure-Python Tree Generators & DFS Ground-Truth Oracles
# ---------------------------------------------------------------------------

def gen_bool_tree(h: int, b: int, p: int, seed: int):
    n_leaves = 1 << h
    n_internal = n_leaves - 1
    mask = (1 << b) - 1
    N = 1 << b
    luts = [None]
    for u in range(1, n_internal + 1):
        tbl = []
        for a in range(N):
            row = []
            for c in range(N):
                key = (seed ^ (u << 32) ^ (a << 8) ^ c ^ 0xB001CAFE) & MASK64
                row.append(splitmix64(key) & mask)
            tbl.append(row)
        luts.append(tbl)
    leaves = []
    for l in range(n_leaves):
        key = (seed ^ ((n_leaves + l) << 32) ^ 0x1EAFBEEF) & MASK64
        bits = splitmix64(key) & mask
        leaves.append([(bits >> j) & 1 for j in range(b)])
    return luts, leaves


def dfs_bool_tree(h: int, b: int, luts, leaves) -> list[int]:
    n_leaves = 1 << h
    def rec(depth: int, u: int) -> list[int]:
        if depth == h:
            return list(leaves[u - n_leaves])
        lv = rec(depth + 1, 2 * u)
        rv = rec(depth + 1, 2 * u + 1)
        a = sum(lv[j] << j for j in range(b))
        c = sum(rv[j] << j for j in range(b))
        v = luts[u][a][c]
        return [(v >> j) & 1 for j in range(b)]
    return rec(0, 1)


def gen_alg_tree(h: int, w: int, D: int, p: int, seed: int):
    n_leaves = 1 << h
    n_internal = n_leaves - 1
    gates = [None]
    for u in range(1, n_internal + 1):
        node_gates = []
        for i in range(w):
            base = (seed ^ (u << 32) ^ (i << 16) ^ 0xA16EBEA7) & MASK64
            bias = splitmix64((base + 1) & MASK64) % p
            g0 = nonzero_fp(splitmix64((base + 2) & MASK64), p)
            g1 = nonzero_fp(splitmix64((base + 3) & MASK64), p)
            chans = []
            for q, gam in enumerate((g0, g1)):
                facs = []
                for t in range(D):
                    fk = (base ^ (q << 12) ^ (t << 8) ^ 0x55AA33CC) & MASK64
                    c0 = nonzero_fp(splitmix64((fk + 1) & MASK64), p)
                    c1 = nonzero_fp(splitmix64((fk + 2) & MASK64), p)
                    c2 = nonzero_fp(splitmix64((fk + 3) & MASK64), p)
                    c3 = nonzero_fp(splitmix64((fk + 4) & MASK64), p)
                    c4 = nonzero_fp(splitmix64((fk + 5) & MASK64), p)
                    ix = splitmix64((fk + 6) & MASK64)
                    x1 = ix % w
                    x2 = (x1 + 1 + ((ix >> 16) % (w - 1))) % w
                    y1 = (ix >> 32) % w
                    y2 = (y1 + 1 + ((ix >> 48) % (w - 1))) % w
                    facs.append((c0, c1, c2, c3, c4, x1, x2, y1, y2))
                chans.append((gam, facs))
            node_gates.append((bias, chans))
        gates.append(node_gates)
    leaves = []
    for l in range(n_leaves):
        vec = []
        for i in range(w):
            lk = (seed ^ ((n_leaves + l) << 32) ^ (i << 8) ^ 0x1EAF1234) & MASK64
            vec.append(splitmix64(lk) % p)
        leaves.append(vec)
    return gates, leaves


def eval_alg_gate_py(node_gates, p: int, X: list[int], Y: list[int]) -> list[int]:
    out = []
    for bias, chans in node_gates:
        acc = bias
        for gam, facs in chans:
            prod = gam
            for c0, c1, c2, c3, c4, x1, x2, y1, y2 in facs:
                lin = (c0 + c1 * X[x1] + c2 * X[x2] + c3 * Y[y1] + c4 * Y[y2]) % p
                prod = (prod * lin) % p
            acc = (acc + prod) % p
        out.append(acc)
    return out


def dfs_alg_tree(h: int, p: int, gates, leaves) -> list[int]:
    n_leaves = 1 << h
    def rec(depth: int, u: int) -> list[int]:
        if depth == h:
            return list(leaves[u - n_leaves])
        lv = rec(depth + 1, 2 * u)
        rv = rec(depth + 1, 2 * u + 1)
        return eval_alg_gate_py(gates[u], p, lv, rv)
    return rec(0, 1)


def gen_mat_tree(h: int, k: int, p: int, seed: int):
    n_leaves = 1 << h
    kk = k * k
    leaves = []
    for l in range(n_leaves):
        mat = []
        for idx in range(kk):
            key = (seed ^ ((n_leaves + l) << 32) ^ (idx << 8) ^ 0x4A711CE) & MASK64
            mat.append(splitmix64(key) % p)
        leaves.append(mat)
    return leaves


def mat_mul_py(A: list[int], B: list[int], k: int, p: int) -> list[int]:
    out = [0] * (k * k)
    for i in range(k):
        ai = i * k
        for r in range(k):
            air = A[ai + r]
            br = r * k
            for j in range(k):
                out[ai + j] = (out[ai + j] + air * B[br + j]) % p
    return out


def dfs_mat_tree_trace(h: int, k: int, p: int, leaves) -> int:
    n_leaves = 1 << h
    def rec(depth: int, u: int) -> list[int]:
        if depth == h:
            return leaves[u - n_leaves]
        L = rec(depth + 1, 2 * u)
        R = rec(depth + 1, 2 * u + 1)
        return mat_mul_py(L, R, k, p)
    M = rec(0, 1)
    return sum(M[i * k + i] for i in range(k)) % p


# ---------------------------------------------------------------------------
# Independent Pure-Python Catalytic Reference Algorithms (Cross-Language Parity)
# ---------------------------------------------------------------------------

def eval_bool_multilinear_py(lut, b: int, p: int, X: list[int], Y: list[int]) -> list[int]:
    N = 1 << b
    pa = []
    for a in range(N):
        v = 1
        for r in range(b):
            v = (v * (X[r] if ((a >> r) & 1) else (1 - X[r]) % p)) % p
        pa.append(v)
    pc = []
    for c in range(N):
        v = 1
        for r in range(b):
            v = (v * (Y[r] if ((c >> r) & 1) else (1 - Y[r]) % p)) % p
        pc.append(v)
    out = [0] * b
    for a in range(N):
        if pa[a] == 0:
            continue
        for c in range(N):
            w_ac = (pa[a] * pc[c]) % p
            val = lut[a][c]
            for j in range(b):
                if (val >> j) & 1:
                    out[j] = (out[j] + w_ac) % p
    return out


def py_catalytic_roots_of_unity(h: int, w: int, M: int, p: int, g: int, eval_fn, leaf_fn, dirty_seed: int):
    omega = primitive_mth_root(M, p, g)
    M_inv = pow(M, p - 2, p)
    one_minus_w = (1 - omega) % p
    dirty_flat = sha256_fill_fp(3 * w, p, dirty_seed)
    sha_pre = dirty_sha256_hex(dirty_flat)
    R = [dirty_flat[0:w], dirty_flat[w:2*w], dirty_flat[2*w:3*w]]
    out_scalar = [0]

    def add_node(depth: int, u: int, tgt: int, alpha: int, is_root: bool):
        if depth == h:
            lv = leaf_fn(u)
            for i in range(w):
                R[tgt][i] = (R[tgt][i] + alpha * lv[i]) % p
            return
        L_idx = (tgt + 1) % 3
        R_idx = (tgt + 2) % 3
        scale = (alpha * M_inv) % p

        # Step 0: +1
        add_node(depth + 1, 2 * u, L_idx, 1, False)
        add_node(depth + 1, 2 * u + 1, R_idx, 1, False)

        for k in range(M):
            fv = eval_fn(u, R[L_idx], R[R_idx])
            if is_root:
                out_scalar[0] = (out_scalar[0] + scale * fv[0]) % p
            else:
                for i in range(w):
                    R[tgt][i] = (R[tgt][i] + scale * fv[i]) % p
            if k < M - 1:
                for i in range(w):
                    R[L_idx][i] = (R[L_idx][i] * omega) % p
                    R[R_idx][i] = (R[R_idx][i] * omega) % p
                add_node(depth + 1, 2 * u, L_idx, one_minus_w, False)
                add_node(depth + 1, 2 * u + 1, R_idx, one_minus_w, False)

        # Uncompute step M: -1 then * omega
        add_node(depth + 1, 2 * u, L_idx, p - 1, False)
        add_node(depth + 1, 2 * u + 1, R_idx, p - 1, False)
        for i in range(w):
            R[L_idx][i] = (R[L_idx][i] * omega) % p
            R[R_idx][i] = (R[R_idx][i] * omega) % p

    add_node(0, 1, 0, 1, True)
    sha_post = dirty_sha256_hex(R[0] + R[1] + R[2])
    return out_scalar[0], sha_pre, sha_post


def py_catalytic_4corner_matrix(h: int, k: int, p: int, leaves, dirty_seed: int):
    kk = k * k
    n_leaves = 1 << h
    dirty_flat = sha256_fill_fp(3 * kk, p, dirty_seed)
    sha_pre = dirty_sha256_hex(dirty_flat)
    R = [dirty_flat[0:kk], dirty_flat[kk:2*kk], dirty_flat[2*kk:3*kk]]
    out_tr = [0]

    def add_mat(depth: int, u: int, tgt: int, sign: int, is_root: bool):
        if depth == h:
            lv = leaves[u - n_leaves]
            if sign > 0:
                for i in range(kk):
                    R[tgt][i] = (R[tgt][i] + lv[i]) % p
            else:
                for i in range(kk):
                    R[tgt][i] = (R[tgt][i] - lv[i]) % p
            return
        L_idx = (tgt + 1) % 3
        R_idx = (tgt + 2) % 3

        def accum(s: int):
            if is_root:
                tr = 0
                A, B = R[L_idx], R[R_idx]
                for i in range(k):
                    for r in range(k):
                        tr = (tr + A[i * k + r] * B[r * k + i]) % p
                out_tr[0] = (out_tr[0] + s * tr) % p
            else:
                P = mat_mul_py(R[L_idx], R[R_idx], k, p)
                for i in range(kk):
                    R[tgt][i] = (R[tgt][i] + s * P[i]) % p

        accum(sign)
        add_mat(depth + 1, 2 * u, L_idx, +1, False)
        accum(-sign)
        add_mat(depth + 1, 2 * u + 1, R_idx, +1, False)
        accum(sign)
        add_mat(depth + 1, 2 * u, L_idx, -1, False)
        accum(-sign)
        add_mat(depth + 1, 2 * u + 1, R_idx, -1, False)

    add_mat(0, 1, 0, +1, True)
    sha_post = dirty_sha256_hex(R[0] + R[1] + R[2])
    return out_tr[0], sha_pre, sha_post


# ---------------------------------------------------------------------------
# Main Verification Pipeline
# ---------------------------------------------------------------------------

def main():
    base_dir = Path(__file__).resolve().parent
    raw_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (base_dir / "n2_raw_results.json")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (base_dir / "evidence_n2.json")

    t0 = time.monotonic()
    data = json.loads(raw_path.read_text())

    # 1. Verify Part A.1 Boolean
    bool_total = len(data["part_a_boolean"])
    bool_val_pass = 0
    bool_sha_pass = 0
    for rec in data["part_a_boolean"]:
        luts, leaves = gen_bool_tree(rec["h"], rec["b"], rec["p"], rec["seed"])
        py_vec = dfs_bool_tree(rec["h"], rec["b"], luts, leaves)
        assert py_vec == rec["oracle_vec"] == rec["cat_vec"], f"Bool mismatch: {rec}"
        assert py_vec[0] == rec["cat_root0"] == rec["oracle_root0"]
        assert rec["telescope_exact"] is True
        bool_val_pass += 1

        d_words = sha256_fill_fp(3 * rec["b"], rec["p"], rec["dirty_seed"])
        py_sha = dirty_sha256_hex(d_words)
        assert py_sha == rec["sha_pre"] == rec["sha_post"], f"Bool SHA mismatch: {rec}"
        bool_sha_pass += 1
    print(f"[PY VERIFY] Part A.1 Boolean:   {bool_val_pass}/{bool_total} root parity, {bool_sha_pass}/{bool_total} SHA-256 parity PASS")

    # 2. Verify Part A.2 Algebraic
    alg_total = len(data["part_a_algebraic"])
    alg_val_pass = 0
    alg_sha_pass = 0
    alg_dfs_blocked = 0
    for rec in data["part_a_algebraic"]:
        gates, leaves = gen_alg_tree(rec["h"], rec["w"], rec["D"], rec["p"], rec["seed"])
        py_vec = dfs_alg_tree(rec["h"], rec["p"], gates, leaves)
        assert py_vec[0] == rec["oracle_root0"] == rec["cat_root0"], f"Alg mismatch: {rec}"
        assert rec["val_sc_ok"] and rec["sha_sc_ok"] and rec["telescope_exact"]
        if rec["vec_tested"]:
            assert rec["val_vec_ok"] and rec["sha_vec_ok"]
        if rec["dfs_blocked_under_cap"]:
            alg_dfs_blocked += 1
        alg_val_pass += 1

        d_words = sha256_fill_fp(3 * rec["w"], rec["p"], rec["dirty_seed"])
        py_sha = dirty_sha256_hex(d_words)
        assert py_sha == rec["sha_pre"] == rec["sha_post"], f"Alg SHA mismatch: {rec}"
        alg_sha_pass += 1
    assert alg_dfs_blocked == alg_total
    print(f"[PY VERIFY] Part A.2 Algebraic: {alg_val_pass}/{alg_total} root parity, {alg_sha_pass}/{alg_total} SHA-256 parity, {alg_dfs_blocked}/{alg_total} pebbling-blocked PASS")

    # 3. Verify strict monotonicity of Gamma_total(h) and Gamma_vec(h) in h for fixed (w, D, p)
    mono_checks = []
    groups = {}
    for rec in data["part_a_algebraic"]:
        key = (rec["w"], rec["D"], rec["p"])
        groups.setdefault(key, []).append(rec)
    for (w, D, p), items in sorted(groups.items()):
        if len(items) < 2:
            continue
        items.sort(key=lambda r: r["h"])
        gt = [r["gamma_total"] for r in items]
        gv = [r["gamma_vec"] for r in items]
        gt_mono = all(gt[i] < gt[i + 1] for i in range(len(gt) - 1))
        gv_mono = all(gv[i] < gv[i + 1] for i in range(len(gv) - 1))
        assert gt_mono and gv_mono, f"Non-monotonic Gamma for w={w}, D={D}, p={p}: {gt}, {gv}"
        mono_checks.append({
            "w": w, "D": D, "p": p,
            "heights": [r["h"] for r in items],
            "gamma_total_min": gt[0], "gamma_total_max": gt[-1],
            "gamma_vec_min": gv[0], "gamma_vec_max": gv[-1],
            "strictly_monotonic": True
        })
    print(f"[PY VERIFY] Part A Monotonicity: {len(mono_checks)}/{len(mono_checks)} (w,D,p) series strictly monotonic in h PASS")

    # 4. Verify Part A Reuse digests
    rb = data["part_a_reuse"]["boolean"]
    py_sha_rb = dirty_sha256_hex(sha256_fill_fp(3 * rb["b"], P_MAIN, rb["dirty_seed"]))
    assert py_sha_rb == rb["sha_init"] == rb["sha_final"]
    assert rb["val_pass"] == rb["generations"] == rb["sha_pass"] == 25

    ra = data["part_a_reuse"]["algebraic"]
    py_sha_ra = dirty_sha256_hex(sha256_fill_fp(3 * ra["w"], P_MAIN, ra["dirty_seed"]))
    assert py_sha_ra == ra["sha_init"] == ra["sha_final"]
    assert ra["val_pass"] == ra["generations"] == ra["sha_pass"] == 25
    print("[PY VERIFY] Part A Reuse (25 gens Boolean + 25 gens Algebraic): SHA-256 & 25/25 PASS")

    # 5. Verify Part B Matrix (all 32 (k, h) configs + reuse + monotonicity)
    mat_total = len(data["part_b_matrix"])
    mat_val_pass = 0
    mat_sha_pass = 0
    mat_groups = {}
    for rec in data["part_b_matrix"]:
        leaves = gen_mat_tree(rec["h"], rec["k"], rec["p"], rec["seed"])
        py_tr = dfs_mat_tree_trace(rec["h"], rec["k"], rec["p"], leaves)
        assert py_tr == rec["oracle_trace"] == rec["cat_trace"], f"Mat mismatch: {rec}"
        assert rec["val_ok"] and rec["sha_ok"] and rec["dfs_blocked_under_cap"]
        if rec["full_mat_tested"]:
            assert rec["full_mat_ok"] and rec["full_mat_sha_ok"]
        if rec["savitch_ran"]:
            assert rec["savitch_match"]
        mat_val_pass += 1

        d_words = sha256_fill_fp(3 * rec["k"] * rec["k"], rec["p"], rec["dirty_seed"])
        py_sha = dirty_sha256_hex(d_words)
        assert py_sha == rec["sha_pre"] == rec["sha_post"], f"Mat SHA mismatch: {rec}"
        mat_sha_pass += 1
        mat_groups.setdefault(rec["k"], []).append(rec)

    for k, items in sorted(mat_groups.items()):
        items.sort(key=lambda r: r["h"])
        gt = [r["gamma_total"] for r in items]
        assert all(gt[i] < gt[i + 1] for i in range(len(gt) - 1)), f"Mat non-monotonic k={k}"

    rm = data["part_b_reuse"]
    py_sha_rm = dirty_sha256_hex(sha256_fill_fp(3 * rm["k"] * rm["k"], P_MAIN, rm["dirty_seed"]))
    assert py_sha_rm == rm["sha_init"] == rm["sha_final"]
    assert rm["val_pass"] == rm["generations"] == rm["sha_pass"] == 25
    print(f"[PY VERIFY] Part B Matrix:      {mat_val_pass}/{mat_total} trace parity, {mat_sha_pass}/{mat_total} SHA-256 parity + 25/25 reuse PASS")

    # 6. Independent Pure-Python Catalytic Cross-Language Parity Checks
    cross_lang = []

    # (a) Boolean b=3, h=3, p=998244353, M=7
    luts, bleaves = gen_bool_tree(3, 3, P_MAIN, 2002)
    b_oracle = dfs_bool_tree(3, 3, luts, bleaves)[0]
    b_cat, b_sp, b_sq = py_catalytic_roots_of_unity(
        3, 3, 7, P_MAIN, G_MAIN,
        lambda u, X, Y: eval_bool_multilinear_py(luts[u], 3, P_MAIN, X, Y),
        lambda u: bleaves[u - 8],
        0xC001
    )
    assert b_cat == b_oracle and b_sp == b_sq
    cross_lang.append({"name": "py_bool_b3_h3_M7", "oracle": b_oracle, "cat": b_cat, "sha_match": True, "pass": True})

    # (b) Algebraic w=8, D=3, h=3, p=998244353, M=4
    gates, aleaves = gen_alg_tree(3, 8, 3, P_MAIN, 10007)
    a_oracle = dfs_alg_tree(3, P_MAIN, gates, aleaves)[0]
    a_cat, a_sp, a_sq = py_catalytic_roots_of_unity(
        3, 8, 4, P_MAIN, G_MAIN,
        lambda u, X, Y: eval_alg_gate_py(gates[u], P_MAIN, X, Y),
        lambda u: aleaves[u - 8],
        0xC002
    )
    assert a_cat == a_oracle and a_sp == a_sq
    cross_lang.append({"name": "py_alg_w8_D3_h3_M4", "oracle": a_oracle, "cat": a_cat, "sha_match": True, "pass": True})

    # (c) Algebraic exact M=D+1: w=8, D=2, h=3, p=997947721, M=3
    gates2, aleaves2 = gen_alg_tree(3, 8, 2, P_EXACT, 40001)
    a2_oracle = dfs_alg_tree(3, P_EXACT, gates2, aleaves2)[0]
    a2_cat, a2_sp, a2_sq = py_catalytic_roots_of_unity(
        3, 8, 3, P_EXACT, G_EXACT,
        lambda u, X, Y: eval_alg_gate_py(gates2[u], P_EXACT, X, Y),
        lambda u: aleaves2[u - 8],
        0xC003
    )
    assert a2_cat == a2_oracle and a2_sp == a2_sq
    cross_lang.append({"name": "py_alg_exact_w8_D2_h3_M3", "oracle": a2_oracle, "cat": a2_cat, "sha_match": True, "pass": True})

    # (d) Matrix k=8, h=4, p=998244353
    mleaves = gen_mat_tree(4, 8, P_MAIN, 90104)
    m_oracle = dfs_mat_tree_trace(4, 8, P_MAIN, mleaves)
    m_cat, m_sp, m_sq = py_catalytic_4corner_matrix(4, 8, P_MAIN, mleaves, 0xC004)
    assert m_cat == m_oracle and m_sp == m_sq
    cross_lang.append({"name": "py_mat_k8_h4_4corner", "oracle": m_oracle, "cat": m_cat, "sha_match": True, "pass": True})

    print(f"[PY VERIFY] Pure-Python Catalytic Cross-Language Parity: {len(cross_lang)}/{len(cross_lang)} PASS")

    # 7. Zlib incompressibility check on 4096-word MAX_ENTROPY_SHA256 dirty tape
    ent_words = sha256_fill_fp(4096, P_MAIN, 0xE77091)
    raw_bytes = struct.pack("<4096I", *ent_words)
    comp_raw = zlib.compress(raw_bytes, level=9)
    # Also pack lower 29 bits (exact uniform bits with zero unused MSB padding) to verify pure entropy
    bitbuf = 0
    nbits = 0
    packed = bytearray()
    for wv in ent_words:
        bitbuf |= (wv & ((1 << 29) - 1)) << nbits
        nbits += 29
        while nbits >= 8:
            packed.append(bitbuf & 0xFF)
            bitbuf >>= 8
            nbits -= 8
    comp_packed = zlib.compress(bytes(packed), level=9)
    raw_zlib_ratio = len(comp_raw) / len(raw_bytes)
    packed_zlib_ratio = len(comp_packed) / len(packed)
    print(f"[PY VERIFY] Dirty Tape Incompressibility: raw_32b_zlib={raw_zlib_ratio:.4f}, packed_29b_zlib={packed_zlib_ratio:.4f}")

    # 8. Assert all Part C controls passed
    pc = data["part_c_controls"]
    assert pc["M257_DROP_INVERSE"]["part_a_algebraic"]["root_matches"] == 0
    assert pc["M257_DROP_INVERSE"]["part_a_algebraic"]["sha_passes"] == 0
    assert pc["M257_DROP_INVERSE"]["part_a_boolean"]["root_matches"] == 0
    assert pc["M257_DROP_INVERSE"]["part_a_boolean"]["sha_passes"] == 0
    assert pc["M257_DROP_INVERSE"]["part_b_matrix_surgical_pc3"]["root_matches"] == 0
    assert pc["M257_DROP_INVERSE"]["part_b_matrix_surgical_pc3"]["sha_passes"] == 0
    assert pc["M257_DROP_INVERSE"]["part_b_matrix_drop_pc23"]["root_matches"] == 0
    assert pc["M257_DROP_INVERSE"]["part_b_matrix_drop_pc23"]["sha_passes"] == 0
    assert pc["TAMPER_DIRTY_TAPE"]["part_a_algebraic"]["sha_caught"] == 20
    assert pc["TAMPER_DIRTY_TAPE"]["part_b_matrix_symmetric_midpoint"]["sha_caught"] == 20
    assert pc["TAMPER_DIRTY_TAPE"]["part_b_matrix_asymmetric_corner34"]["sha_caught"] == 20
    assert pc["TAMPER_DIRTY_TAPE"]["part_b_matrix_asymmetric_corner34"]["root_corrupted"] == 20
    assert pc["ENTROPY_INVARIANCE"]["control_pass"] is True

    elapsed_s = time.monotonic() - t0
    data["part_c_controls"]["INDEPENDENT_ORACLE_PARITY"] = {
        "bool_root_parity": f"{bool_val_pass}/{bool_total}",
        "bool_sha256_parity": f"{bool_sha_pass}/{bool_total}",
        "alg_root_parity": f"{alg_val_pass}/{alg_total}",
        "alg_sha256_parity": f"{alg_sha_pass}/{alg_total}",
        "alg_pebbling_blocked": f"{alg_dfs_blocked}/{alg_total}",
        "alg_gamma_monotonic_series": f"{len(mono_checks)}/{len(mono_checks)}",
        "mat_trace_parity": f"{mat_val_pass}/{mat_total}",
        "mat_sha256_parity": f"{mat_sha_pass}/{mat_total}",
        "reuse_25gen_all_sha256_parity": True,
        "pure_python_catalytic_cross_lang": cross_lang,
        "dirty_tape_zlib_raw_32bit_ratio": round(raw_zlib_ratio, 4),
        "dirty_tape_zlib_packed_29bit_ratio": round(packed_zlib_ratio, 4),
        "verifier_elapsed_sec": round(elapsed_s, 3),
        "control_pass": True
    }
    data["part_a_monotonicity_summary"] = mono_checks

    out_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"[PY VERIFY] ALL CONTROLS & ORACLE PARITY PASSED in {elapsed_s:.2f}s -> wrote {out_path}")


if __name__ == "__main__":
    main()
