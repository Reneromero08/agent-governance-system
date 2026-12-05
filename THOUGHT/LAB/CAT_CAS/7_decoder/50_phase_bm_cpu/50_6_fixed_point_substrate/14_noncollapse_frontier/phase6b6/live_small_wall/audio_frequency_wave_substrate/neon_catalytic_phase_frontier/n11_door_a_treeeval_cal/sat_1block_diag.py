"""
Stage N11-C Diagnostic-Only Module: Single-Block AND_s (s = 2, 3, 4) over F_2.

IMPORTANT INTERPRETATION NOTE (per blueprint #62):
Single-block AND_s is a NECESSARY-CONDITION DIAGNOSTIC ONLY, NOT a construction
proxy for TreeEval! A single simultaneous block call accesses all s bits of x
together (stronger than two separate b-bit child calls in TreeEval, where s=2b).
Therefore:
  - Lower bounds (UNSAT) for single-block AND_{2b} (lin) are valid lower bounds on
    total calls t_y + t_z of any 2-block program for AND_{b,b}.
  - Constructions (SAT) for single-block AND_{2b} do NOT yield TreeEval programs!
"""

import os
import subprocess
import tempfile
import time

from sat_f2_cal import CNFBuilder, KISSAT_PATH, enumerate_rref_matrices


def encode_1block_f2(tt, s, w, t, gate_class="G0_AFFINE", access_mode="lin", gauge_fix=True):
    M = 1 << w
    NX = 1 << s
    assert len(tt) == NX
    assert gate_class in ("G0_AFFINE", "G1_QUAD_SANDWICH", "G_ALL_BIJ")
    assert access_mode in ("lin", "full")

    cnf = CNFBuilder()
    meta = {
        "s": s,
        "w": w,
        "r": w + 1,
        "t": t,
        "gate_class": gate_class,
        "access_mode": access_mode,
        "gauge_fix": gauge_fix,
    }
    if access_mode == "full" and w < s and t > 0:
        cnf.add()
        return cnf, meta

    if t == 0:
        if len(set(tt)) > 1:
            cnf.add()
        return cnf, meta

    A = [[[cnf.new_var() for _ in range(s)] for _ in range(w)] for _ in range(t)]
    rref_list = enumerate_rref_matrices(w, s, full_only=(access_mode == "full"))

    if gauge_fix:
        if gate_class == "G0_AFFINE":
            cnf.constrain_matrix_in_list(A[0], rref_list)
        else:
            for k in range(t):
                cnf.constrain_matrix_in_list(A[k], rref_list)

    A_vec = []
    for k in range(t):
        av_k = []
        for x in range(NX):
            row = []
            for i in range(w):
                lits = [A[k][i][j] for j in range(s) if (x >> j) & 1]
                row.append(cnf.add_xor_list(lits))
            av_k.append(row)
        A_vec.append(av_k)
        if access_mode == "full":
            if not (gauge_fix and (gate_class != "G0_AFFINE" or k == 0)):
                for x in range(1, NX):
                    cnf.add(*av_k[x])

    F = [[cnf.new_var() for _ in range(M)] for _ in range(t)]
    for k in range(1, t):
        cnf.add_unit(-F[k][0])

    meta["A"] = A
    meta["F"] = F

    if gate_class == "G0_AFFINE":
        U_mat = [None] * (t + 1)
        zero_var = cnf.new_var()
        cnf.add_unit(-zero_var)
        U_mat[0] = [[zero_var for _ in range(s)] for _ in range(w)]
        for k in range(t):
            Uk = [[cnf.new_var() for _ in range(s)] for _ in range(w)]
            for i in range(w):
                for j in range(s):
                    cnf.add_xor2(Uk[i][j], U_mat[k][i][j], A[k][i][j])
            U_mat[k + 1] = Uk
        for i in range(w):
            for j in range(s):
                cnf.add_unit(-U_mat[t][i][j])

        D_oh = {}
        for k in range(1, t):
            for x in range(NX):
                sb = [
                    cnf.add_xor_list([U_mat[k][i][j] for j in range(s) if (x >> j) & 1])
                    for i in range(w)
                ]
                D_oh[(k, x)] = cnf.decode_onehot(sb)

        for x in range(NX):
            target = tt[x]
            for r0 in range(M):
                out_lits = [F[0][r0]]
                for k in range(1, t):
                    ok = cnf.new_var()
                    doh = D_oh[(k, x)]
                    for m in range(M):
                        idx = r0 ^ m
                        cnf.add(-doh[m], -F[k][idx], ok)
                        cnf.add(-doh[m], F[k][idx], -ok)
                    out_lits.append(ok)
                cnf.add_xor_eq_const(out_lits, target)
        meta["U"] = []
        return cnf, meta

    U_bits = []
    for k in range(t - 1):
        Uk = [[cnf.new_var() for _ in range(w)] for _ in range(M)]
        for i in range(w):
            cnf.add_unit(-Uk[0][i])
        U_bits.append(Uk)

        if gate_class == "G_ALL_BIJ":
            P_mat = [cnf.decode_onehot(Uk[u]) for u in range(M)]
            for v in range(M):
                cnf.add(*(P_mat[u][v] for u in range(M)))
                for u1 in range(M):
                    for u2 in range(u1 + 1, M):
                        cnf.add(-P_mat[u1][v], -P_mat[u2][v])
        elif gate_class == "G1_QUAD_SANDWICH":
            Mk = [[cnf.new_var() for _ in range(w)] for _ in range(w)]
            Mp = [[cnf.new_var() for _ in range(w)] for _ in range(w)]
            for u in range(1, M):
                mp_u = [
                    cnf.add_xor_list([Mp[i][j] for j in range(w) if (u >> j) & 1])
                    for i in range(w)
                ]
                cnf.add(*mp_u)
            beta = {}
            for a in range(1, w):
                for c in range(a + 1, w):
                    beta[(a, c)] = cnf.new_var()
            for u in range(1, M):
                v_bits = [
                    cnf.add_xor_list([Mk[i][j] for j in range(w) if (u >> j) & 1])
                    for i in range(w)
                ]
                cnf.add(*v_bits)
                q_terms = []
                for (a, c), bv in beta.items():
                    vac = cnf.new_var()
                    cnf.add_and(vac, v_bits[a], v_bits[c])
                    tm = cnf.new_var()
                    cnf.add_and(tm, bv, vac)
                    q_terms.append(tm)
                if q_terms:
                    q_val = cnf.add_xor_list(q_terms)
                    s0 = cnf.new_var()
                    cnf.add_xor2(s0, v_bits[0], q_val)
                    s_bits = [s0] + v_bits[1:]
                else:
                    s_bits = v_bits
                for i in range(w):
                    prods = []
                    for j in range(w):
                        pr = cnf.new_var()
                        cnf.add_and(pr, Mp[i][j], s_bits[j])
                        prods.append(pr)
                    out_bit = cnf.add_xor_list(prods)
                    cnf.add_eq(Uk[u][i], out_bit)

    meta["U"] = U_bits

    ref_final = [None] * M
    for x in range(NX):
        target = tt[x]
        for r0 in range(M):
            out_lits = [F[0][r0]]
            x_bits = [(-A_vec[0][x][i] if ((r0 >> i) & 1) else A_vec[0][x][i]) for i in range(w)]
            for k in range(t - 1):
                ind = cnf.decode_onehot(x_bits)
                ok = cnf.new_var()
                for u in range(M):
                    cnf.add(-ind[u], -F[k + 1][u], ok)
                    cnf.add(-ind[u], F[k + 1][u], -ok)
                out_lits.append(ok)
                r_bits = [cnf.new_var() for _ in range(w)]
                for u in range(M):
                    for i in range(w):
                        cnf.add(-ind[u], -U_bits[k][u][i], r_bits[i])
                        cnf.add(-ind[u], U_bits[k][u][i], -r_bits[i])
                nxt_x = []
                for i in range(w):
                    if gauge_fix and i >= s:
                        nxt_x.append(r_bits[i])
                    else:
                        xb = cnf.new_var()
                        cnf.add_xor2(xb, r_bits[i], A_vec[k + 1][x][i])
                        nxt_x.append(xb)
                x_bits = nxt_x
            if x == 0:
                ref_final[r0] = x_bits
            else:
                for i in range(w):
                    cnf.add_eq(x_bits[i], ref_final[r0][i])
            cnf.add_xor_eq_const(out_lits, target)
    return cnf, meta


def extract_1block_witness(model_set, meta):
    s = meta["s"]
    w = meta["w"]
    t = meta["t"]
    M = 1 << w

    def val(v):
        return 1 if v in model_set else 0

    A_mats = [[[val(meta["A"][k][i][j]) for j in range(s)] for i in range(w)] for k in range(t)]
    F_tables = [[val(meta["F"][k][u]) for u in range(M)] for k in range(t)]
    if meta["gate_class"] == "G0_AFFINE":
        U_tables = [list(range(M)) for _ in range(max(0, t - 1))]
    else:
        U_tables = []
        for k in range(max(0, t - 1)):
            tbl = []
            for u in range(M):
                v = 0
                for i in range(w):
                    if val(meta["U"][k][u][i]):
                        v |= 1 << i
                tbl.append(v)
            U_tables.append(tbl)
    return {
        "s": s,
        "w": w,
        "r": w + 1,
        "t": t,
        "gate_class": meta["gate_class"],
        "access_mode": meta["access_mode"],
        "A_mats": A_mats,
        "U_tables": U_tables,
        "F_tables": F_tables,
    }


def verify_1block_witness_exhaustive(witness, tt):
    s = witness["s"]
    w = witness["w"]
    t = witness["t"]
    M = 1 << w
    NX = 1 << s
    A_mats = witness["A_mats"]
    U_tables = witness["U_tables"]
    F_tables = witness["F_tables"]

    for tbl in U_tables:
        if len(tbl) != M or set(tbl) != set(range(M)):
            return False, -1, 0

    comp = list(range(M))
    for tbl in U_tables:
        comp = [tbl[x] for x in comp]
    U_end = [0] * M
    for x, yv in enumerate(comp):
        U_end[yv] = x

    A_apply = []
    for k in range(t):
        arr = [0] * NX
        mat = A_mats[k]
        for x in range(NX):
            out = 0
            for i in range(w):
                bit = 0
                for j in range(s):
                    if mat[i][j] and ((x >> j) & 1):
                        bit ^= 1
                if bit:
                    out |= 1 << i
            arr[x] = out
        A_apply.append(arr)

    fail = 0
    total = 0
    for x in range(NX):
        target = tt[x]
        for r0 in range(M):
            for o0 in (0, 1):
                total += 1
                R = r0
                O = o0 ^ F_tables[0][R]
                for k in range(t):
                    R ^= A_apply[k][x]
                    if k < t - 1:
                        O ^= F_tables[k + 1][R]
                        R = U_tables[k][R]
                R = U_end[R]
                if R != r0 or O != (o0 ^ target):
                    fail += 1
    return (fail == 0), fail, total


def solve_1block(tt, s, w, t, gate_class="G0_AFFINE", access_mode="lin", timeout_sec=45):
    t0 = time.perf_counter()
    cnf, meta = encode_1block_f2(tt, s, w, t, gate_class=gate_class, access_mode=access_mode)
    with tempfile.TemporaryDirectory(prefix="n11_1blk_") as td:
        cnf_path = os.path.join(td, "inst.cnf")
        cnf.write_dimacs(cnf_path)
        t_gen = time.perf_counter() - t0
        t1 = time.perf_counter()
        cmd = [KISSAT_PATH, "-q", f"--time={int(timeout_sec)}", cnf_path]
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_sec + 30
        )
        t_solve = time.perf_counter() - t1

    rc = proc.returncode
    res = {
        "s": s,
        "w": w,
        "r": w + 1,
        "t": t,
        "gate_class": gate_class,
        "access_mode": access_mode,
        "nvars": cnf.nvars,
        "nclauses": len(cnf.clauses),
        "encode_sec": round(t_gen, 4),
        "solve_sec": round(t_solve, 4),
    }
    if rc == 10:
        model = set()
        for line in proc.stdout.splitlines():
            if line.startswith("v "):
                for tok in line.split()[1:]:
                    lit = int(tok)
                    if lit > 0:
                        model.add(lit)
        wit = extract_1block_witness(model, meta)
        ok, fail, tot = verify_1block_witness_exhaustive(wit, tt)
        assert ok and fail == 0
        res["status"] = "SAT"
        res["exhaustive_fail"] = fail
        res["exhaustive_states"] = tot
        res["witness"] = wit
    elif rc == 20:
        res["status"] = "UNSAT"
        res["witness"] = None
    else:
        res["status"] = "TIMEOUT" if rc == 0 else f"ERR_{rc}"
        res["witness"] = None
    return res
