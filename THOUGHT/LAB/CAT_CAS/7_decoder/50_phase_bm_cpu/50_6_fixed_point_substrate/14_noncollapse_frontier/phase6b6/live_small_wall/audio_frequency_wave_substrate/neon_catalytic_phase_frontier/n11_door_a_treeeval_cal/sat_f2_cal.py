"""
Stage N11-C: Exact SAT Encoder for 2-Block Passive Catalytic Register Programs over F_2.

Supported gate classes (monotone hierarchy for work-register updates U_k between calls):
  - G0_AFFINE: arbitrary invertible affine updates AGL_w(F_2) (CNOT/NOT);
               equivalent by conjugation to pure translations R^(k) = R_0 + U_k y + V_k z.
               Uses exact lossless RREF gauge-fixing on A_0 via global GL_w(F_2).
  - G1_QUAD_SANDWICH: M'_k o Shear_k o M_k per segment, where M_k, M'_k in GL_w(F_2)
               (arbitrary CNOTs) and Shear_k is 1 single-register quadratic shear
               v_0 <- v_0 XOR q_{deg 2}(v_{1..w-1}). Strictly contains G0_AFFINE and
               G1_AFF_QUAD_SHEAR. Uses exact lossless RREF gauge-fixing on ALL A_k.
  - G_ALL_BIJ: arbitrary bijection U_k in S_{2^w} per segment (complete unrestricted
               passive register program model over F_2: every finite sequence of basic
               register instructions R_i <- R_i XOR p(R_{!=i}) of any length).
               Uses exact lossless RREF gauge-fixing on ALL A_k (in 'full' mode,
               every A_k is fixed WLOG to [I_b; 0]).

In all classes:
  - Passive output updates F_k: F_2^w -> F_2 are UNRESTRICTED arbitrary Boolean functions.
  - Block access mode 'lin': R <- R XOR A_k x_{sigma_k} for any A_k in F_2^{w x b}.
  - Block access mode 'full': same with rank(A_k) = b (requires w >= b).
  - Optional allow_direct_output_input: allows O <- O XOR c_k . x_{sigma_k}.
"""

import itertools
import os
import subprocess
import tempfile
import time


KISSAT_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "n10_t0_sat_calibration",
        "logs",
        "kissat-4.0.4",
        "build",
        "kissat",
    )
)


def enumerate_rref_matrices(w, b, full_only=False):
    """
    Enumerate all canonical w x b RREF matrices over F_2.
    Every A in F_2^{w x b} is left-GL_w(F_2)-equivalent to a unique matrix in this list.
    """
    max_rk = min(w, b)
    min_rk = b if full_only else 0
    mats = []
    if full_only and w < b:
        return mats
    for rk in range(min_rk, max_rk + 1):
        for piv_cols in itertools.combinations(range(b), rk):
            piv_set = set(piv_cols)
            # Free positions: row p (0 <= p < rk), col c > piv_cols[p], c not in piv_set
            free_pos = []
            for p in range(rk):
                for c in range(piv_cols[p] + 1, b):
                    if c not in piv_set:
                        free_pos.append((p, c))
            for vals in itertools.product((0, 1), repeat=len(free_pos)):
                mat = [[0] * b for _ in range(w)]
                for p, c in enumerate(piv_cols):
                    mat[p][c] = 1
                for (p, c), v in zip(free_pos, vals):
                    mat[p][c] = v
                mats.append(mat)
    return mats


class CNFBuilder:
    def __init__(self):
        self.nvars = 0
        self.clauses = []

    def new_var(self):
        self.nvars += 1
        return self.nvars

    def add(self, *lits):
        self.clauses.append(lits)

    def add_unit(self, lit):
        self.clauses.append((lit,))

    def add_eq(self, a, b):
        self.clauses.append((-a, b))
        self.clauses.append((a, -b))

    def add_and(self, out, a, b):
        self.clauses.append((-out, a))
        self.clauses.append((-out, b))
        self.clauses.append((out, -a, -b))

    def add_xor2(self, out, a, b):
        self.clauses.append((-out, -a, -b))
        self.clauses.append((-out, a, b))
        self.clauses.append((out, -a, b))
        self.clauses.append((out, a, -b))

    def add_xor_const(self, a, b, val):
        if val == 0:
            self.add_eq(a, b)
        else:
            self.clauses.append((a, b))
            self.clauses.append((-a, -b))

    def add_xor_list(self, lits):
        if not lits:
            v = self.new_var()
            self.add_unit(-v)
            return v
        cur = lits[0]
        for x in lits[1:]:
            nxt = self.new_var()
            self.add_xor2(nxt, cur, x)
            cur = nxt
        return cur

    def add_xor_eq_const(self, lits, target):
        if not lits:
            if target != 0:
                self.clauses.append(())
            return
        if len(lits) == 1:
            self.add_unit(lits[0] if target == 1 else -lits[0])
            return
        cur = lits[0]
        for x in lits[1:-1]:
            nxt = self.new_var()
            self.add_xor2(nxt, cur, x)
            cur = nxt
        self.add_xor_const(cur, lits[-1], target)

    def add_ite(self, out, cond, t_lit, f_lit):
        self.clauses.append((-cond, -t_lit, out))
        self.clauses.append((-cond, t_lit, -out))
        self.clauses.append((cond, -f_lit, out))
        self.clauses.append((cond, f_lit, -out))

    def add_exactly_one(self, lits):
        self.add(*lits)
        for i in range(len(lits)):
            for j in range(i + 1, len(lits)):
                self.add(-lits[i], -lits[j])

    def add_exactly_k(self, lits, k):
        n = len(lits)
        if k < 0 or k > n:
            self.clauses.append(())
            return
        if k == 0:
            for x in lits:
                self.add_unit(-x)
            return
        if k == n:
            for x in lits:
                self.add_unit(x)
            return
        if k == 1:
            self.add_exactly_one(lits)
            return
        dp = {}
        for j in range(k + 1):
            v = self.new_var()
            dp[(0, j)] = v
            if j == 0:
                self.add_eq(v, -lits[0])
            elif j == 1:
                self.add_eq(v, lits[0])
            else:
                self.add_unit(-v)
        for i in range(1, n):
            x = lits[i]
            for j in range(k + 1):
                v = self.new_var()
                dp[(i, j)] = v
                if j == 0:
                    self.add_and(v, dp[(i - 1, 0)], -x)
                else:
                    self.add_ite(v, x, dp[(i - 1, j - 1)], dp[(i - 1, j)])
            self.add(-dp[(i - 1, k)], -x)
        self.add_unit(dp[(n - 1, k)])

    def decode_onehot(self, bits):
        w = len(bits)
        if w == 0:
            v = self.new_var()
            self.add_unit(v)
            return [v]
        if w == 1:
            return [-bits[0], bits[0]]
        half = w // 2
        lo = self.decode_onehot(bits[:half])
        hi = self.decode_onehot(bits[half:])
        out = []
        for h_lit in hi:
            for l_lit in lo:
                v = self.new_var()
                self.add_and(v, l_lit, h_lit)
                out.append(v)
        return out

    def constrain_matrix_in_list(self, mat_vars, allowed_mats):
        """Constrain w x b boolean variable matrix to equal one of allowed_mats."""
        if len(allowed_mats) == 1:
            m0 = allowed_mats[0]
            for i, row in enumerate(mat_vars):
                for j, v in enumerate(row):
                    self.add_unit(v if m0[i][j] else -v)
            return
        sel = [self.new_var() for _ in range(len(allowed_mats))]
        self.add_exactly_one(sel)
        for idx, m in enumerate(allowed_mats):
            sv = sel[idx]
            for i, row in enumerate(mat_vars):
                for j, v in enumerate(row):
                    self.add(-sv, v if m[i][j] else -v)

    def write_dimacs(self, path):
        with open(path, "w", encoding="ascii") as f:
            f.write(f"p cnf {self.nvars} {len(self.clauses)}\n")
            lines = []
            for cl in self.clauses:
                lines.append(" ".join(str(x) for x in cl) + " 0\n")
                if len(lines) >= 8192:
                    f.write("".join(lines))
                    lines.clear()
            if lines:
                f.write("".join(lines))


def eval_truth_table(fn, b):
    """Return list of P(y, z) in {0, 1} indexed by (y << b) | z for y, z in 0..2^b-1."""
    N = 1 << b
    tt = []
    for y in range(N):
        for z in range(N):
            tt.append(int(fn(y, z)) & 1)
    return tt


def encode_2block_f2(
    tt,
    b,
    w,
    t_y,
    t_z,
    gate_class="G0_AFFINE",
    access_mode="lin",
    fixed_schedule=None,
    symmetry_break_yz=False,
    allow_direct_output_input=False,
    gauge_fix=True,
):
    """
    Encode exact 2-block passive catalytic register program over F_2 into CNF.
    """
    T = t_y + t_z
    M = 1 << w
    NB = 1 << b
    assert len(tt) == NB * NB
    assert gate_class in ("G0_AFFINE", "G1_QUAD_SANDWICH", "G_ALL_BIJ")
    assert access_mode in ("lin", "full")

    cnf = CNFBuilder()
    meta = {
        "b": b,
        "w": w,
        "r": w + 1,
        "t_y": t_y,
        "t_z": t_z,
        "T": T,
        "gate_class": gate_class,
        "access_mode": access_mode,
        "allow_direct_output_input": allow_direct_output_input,
        "gauge_fix": gauge_fix,
    }

    if access_mode == "full" and w < b and T > 0:
        cnf.add()
        return cnf, meta

    if T == 0:
        vals = set(tt)
        if len(vals) > 1:
            cnf.add()
        else:
            F0 = [cnf.new_var() for _ in range(M)]
            c = tt[0]
            for u in range(M):
                cnf.add_unit(F0[u] if c == 1 else -F0[u])
            meta["F"] = [F0]
            meta["S"] = []
            meta["A"] = []
            meta["U"] = []
        return cnf, meta

    # Schedule variables S[k]: 0 means Y, 1 means Z (k = 0..T-1)
    S = [cnf.new_var() for _ in range(T)]
    if fixed_schedule is not None:
        assert len(fixed_schedule) == T
        assert sum(1 for ch in fixed_schedule if ch == "Y") == t_y
        assert sum(1 for ch in fixed_schedule if ch == "Z") == t_z
        for k, ch in enumerate(fixed_schedule):
            cnf.add_unit(-S[k] if ch == "Y" else S[k])
    else:
        cnf.add_exactly_k(S, t_z)
        if symmetry_break_yz and t_y == t_z and T > 0:
            cnf.add_unit(-S[0])

    # Access matrices A[k][i][j] for k=0..T-1, i=0..w-1, j=0..b-1
    A = [[[cnf.new_var() for _ in range(b)] for _ in range(w)] for _ in range(T)]

    rref_list = enumerate_rref_matrices(w, b, full_only=(access_mode == "full"))

    # Apply exact lossless RREF gauge-fixing
    if gauge_fix:
        if gate_class == "G0_AFFINE":
            # Global GL_w(F_2) puts A[0] into canonical RREF
            cnf.constrain_matrix_in_list(A[0], rref_list)
        else:
            # Independent L_0, ..., L_{T-1} in GL_w(F_2) puts EVERY A[k] into RREF!
            for k in range(T):
                cnf.constrain_matrix_in_list(A[k], rref_list)

    # Precompute A_k * vec for every vec in 0..2^b - 1
    A_vec = []
    for k in range(T):
        av_k = []
        for vec in range(NB):
            row = []
            for i in range(w):
                lits = [A[k][i][j] for j in range(b) if (vec >> j) & 1]
                row.append(cnf.add_xor_list(lits))
            av_k.append(row)
        A_vec.append(av_k)
        if access_mode == "full":
            # If gauge_fix didn't already constrain A[k] to full-rank RREF, enforce rank=b
            if not (gauge_fix and (gate_class != "G0_AFFINE" or k == 0)):
                for vec in range(1, NB):
                    cnf.add(*av_k[vec])

    # Optional direct linear output terms c_y in F_2^b, c_z in F_2^b
    direct_out_vars = None
    if allow_direct_output_input:
        cy = [cnf.new_var() for _ in range(b)]
        cz = [cnf.new_var() for _ in range(b)]
        if t_y == 0:
            for v in cy:
                cnf.add_unit(-v)
        if t_z == 0:
            for v in cz:
                cnf.add_unit(-v)
        direct_out_vars = (cy, cz)
        lin_out = [[None] * NB for _ in range(NB)]
        for y in range(NB):
            for z in range(NB):
                lits = [cy[j] for j in range(b) if (y >> j) & 1] + [
                    cz[j] for j in range(b) if (z >> j) & 1
                ]
                lin_out[y][z] = cnf.add_xor_list(lits)
    meta["direct_out"] = direct_out_vars

    # Passive output truth tables F[k][u] for k=0..T-1, u=0..M-1
    F = [[cnf.new_var() for _ in range(M)] for _ in range(T)]
    for k in range(1, T):
        cnf.add_unit(-F[k][0])

    meta["S"] = S
    meta["A"] = A
    meta["F"] = F

    if gate_class == "G0_AFFINE":
        U_mat = [None] * (T + 1)
        V_mat = [None] * (T + 1)
        zero_var = cnf.new_var()
        cnf.add_unit(-zero_var)
        U_mat[0] = [[zero_var for _ in range(b)] for _ in range(w)]
        V_mat[0] = [[zero_var for _ in range(b)] for _ in range(w)]
        for k in range(T):
            Uk = [[cnf.new_var() for _ in range(b)] for _ in range(w)]
            Vk = [[cnf.new_var() for _ in range(b)] for _ in range(w)]
            for i in range(w):
                for j in range(b):
                    add_y = cnf.new_var()
                    add_z = cnf.new_var()
                    cnf.add_and(add_y, -S[k], A[k][i][j])
                    cnf.add_and(add_z, S[k], A[k][i][j])
                    cnf.add_xor2(Uk[i][j], U_mat[k][i][j], add_y)
                    cnf.add_xor2(Vk[i][j], V_mat[k][i][j], add_z)
            U_mat[k + 1] = Uk
            V_mat[k + 1] = Vk

        for i in range(w):
            for j in range(b):
                cnf.add_unit(-U_mat[T][i][j])
                cnf.add_unit(-V_mat[T][i][j])

        D_oh = {}
        for k in range(1, T):
            uy = [
                [
                    cnf.add_xor_list([U_mat[k][i][j] for j in range(b) if (vec >> j) & 1])
                    for i in range(w)
                ]
                for vec in range(NB)
            ]
            vz = [
                [
                    cnf.add_xor_list([V_mat[k][i][j] for j in range(b) if (vec >> j) & 1])
                    for i in range(w)
                ]
                for vec in range(NB)
            ]
            for y in range(NB):
                for z in range(NB):
                    shift_bits = []
                    for i in range(w):
                        sb = cnf.new_var()
                        cnf.add_xor2(sb, uy[y][i], vz[z][i])
                        shift_bits.append(sb)
                    D_oh[(k, y, z)] = cnf.decode_onehot(shift_bits)

        for y in range(NB):
            for z in range(NB):
                target = tt[(y << b) | z]
                for r0 in range(M):
                    out_lits = [F[0][r0]]
                    for k in range(1, T):
                        ok = cnf.new_var()
                        doh = D_oh[(k, y, z)]
                        for m in range(M):
                            idx = r0 ^ m
                            cnf.add(-doh[m], -F[k][idx], ok)
                            cnf.add(-doh[m], F[k][idx], -ok)
                        out_lits.append(ok)
                    if allow_direct_output_input:
                        out_lits.append(lin_out[y][z])
                    cnf.add_xor_eq_const(out_lits, target)

        meta["U"] = []
        return cnf, meta

    # ------------------------------------------------------------------
    # Nonlinear gate classes: G_ALL_BIJ and G1_QUAD_SANDWICH
    # Work transitions U[k]: F_2^w -> F_2^w for k = 0..T-2 (with U[k](0) = 0).
    # ------------------------------------------------------------------
    U_bits = []

    for k in range(T - 1):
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
            # U_k(u) = M'_k * Shear_k(M_k * u)
            # where M_k, M'_k in GL_w(F_2) (enforced via ker = {0}: M*u != 0 for u != 0),
            # and Shear_k flips coord 0 by pure degree-2 form q(v_1, ..., v_{w-1}).
            Mk = [[cnf.new_var() for _ in range(w)] for _ in range(w)]
            Mp = [[cnf.new_var() for _ in range(w)] for _ in range(w)]

            # Enforce ker(Mp) = {0}
            for u in range(1, M):
                mp_u = [
                    cnf.add_xor_list([Mp[i][j] for j in range(w) if (u >> j) & 1])
                    for i in range(w)
                ]
                cnf.add(*mp_u)

            # Pure degree-2 shear coefficients beta[(a, c)] for 1 <= a < c <= w-1
            beta = {}
            for a in range(1, w):
                for c in range(a + 1, w):
                    beta[(a, c)] = cnf.new_var()

            for u in range(1, M):
                # v = M_k * u; enforce ker(M_k) = {0}
                v_bits = [
                    cnf.add_xor_list([Mk[i][j] for j in range(w) if (u >> j) & 1])
                    for i in range(w)
                ]
                cnf.add(*v_bits)

                # Shear_k(v): s_0 = v_0 XOR sum_{1<=a<c} beta[a,c] v_a v_c; s_i = v_i (i >= 1)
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

                # Uk[u] = M'_k * s_bits
                for i in range(w):
                    prods = []
                    for j in range(w):
                        pr = cnf.new_var()
                        cnf.add_and(pr, Mp[i][j], s_bits[j])
                        prods.append(pr)
                    out_bit = cnf.add_xor_list(prods)
                    cnf.add_eq(Uk[u][i], out_bit)

    meta["U"] = U_bits

    # Precompute delta[k][y][z][i]
    delta = []
    for k in range(T):
        dk = [[None] * NB for _ in range(NB)]
        for y in range(NB):
            for z in range(NB):
                bits = []
                for i in range(w):
                    if gauge_fix and i >= b:
                        # Row i >= b is guaranteed 0 in RREF!
                        zvar = cnf.new_var()
                        cnf.add_unit(-zvar)
                        bits.append(zvar)
                    else:
                        d_var = cnf.new_var()
                        cnf.add_ite(d_var, S[k], A_vec[k][z][i], A_vec[k][y][i])
                        bits.append(d_var)
                dk[y][z] = bits
        delta.append(dk)

    ref_final = [None] * M

    for y in range(NB):
        for z in range(NB):
            target = tt[(y << b) | z]
            for r0 in range(M):
                out_lits = [F[0][r0]]
                x_bits = []
                for i in range(w):
                    if (r0 >> i) & 1:
                        x_bits.append(-delta[0][y][z][i])
                    else:
                        x_bits.append(delta[0][y][z][i])

                for k in range(T - 1):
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
                        if gauge_fix and i >= b:
                            nxt_x.append(r_bits[i])
                        else:
                            xb = cnf.new_var()
                            cnf.add_xor2(xb, r_bits[i], delta[k + 1][y][z][i])
                            nxt_x.append(xb)
                    x_bits = nxt_x

                if y == 0 and z == 0:
                    ref_final[r0] = x_bits
                else:
                    for i in range(w):
                        cnf.add_eq(x_bits[i], ref_final[r0][i])

                if allow_direct_output_input:
                    out_lits.append(lin_out[y][z])
                cnf.add_xor_eq_const(out_lits, target)

    return cnf, meta


def extract_witness(model_set, meta):
    b = meta["b"]
    w = meta["w"]
    T = meta["T"]
    M = 1 << w

    def val(v):
        return 1 if v in model_set else 0

    schedule = ["Z" if val(v) == 1 else "Y" for v in meta["S"]]
    A_mats = [
        [[val(meta["A"][k][i][j]) for j in range(b)] for i in range(w)]
        for k in range(T)
    ]
    F_tables = [[val(meta["F"][k][u]) for u in range(M)] for k in range(len(meta["F"]))]

    if meta["gate_class"] == "G0_AFFINE":
        U_tables = [list(range(M)) for _ in range(max(0, T - 1))]
    else:
        U_tables = []
        for k in range(max(0, T - 1)):
            tbl = []
            for u in range(M):
                v = 0
                for i in range(w):
                    if val(meta["U"][k][u][i]):
                        v |= 1 << i
                tbl.append(v)
            U_tables.append(tbl)

    direct_out = None
    if meta["direct_out"] is not None:
        cy, cz = meta["direct_out"]
        direct_out = {
            "c_y": [val(v) for v in cy],
            "c_z": [val(v) for v in cz],
        }

    ranks = []
    for mat in A_mats:
        rows = []
        for i in range(w):
            rv = 0
            for j in range(b):
                if mat[i][j]:
                    rv |= 1 << j
            rows.append(rv)
        rk = 0
        for col in range(b):
            piv = None
            for idx in range(rk, len(rows)):
                if (rows[idx] >> col) & 1:
                    piv = idx
                    break
            if piv is not None:
                rows[rk], rows[piv] = rows[piv], rows[rk]
                for idx in range(len(rows)):
                    if idx != rk and ((rows[idx] >> col) & 1):
                        rows[idx] ^= rows[rk]
                rk += 1
        ranks.append(rk)

    return {
        "b": b,
        "w": w,
        "r": w + 1,
        "t_y": meta["t_y"],
        "t_z": meta["t_z"],
        "T": T,
        "gate_class": meta["gate_class"],
        "access_mode": meta["access_mode"],
        "allow_direct_output_input": meta["allow_direct_output_input"],
        "schedule": "".join(schedule),
        "A_mats": A_mats,
        "A_ranks": ranks,
        "all_full_rank": all(rk == b for rk in ranks),
        "U_tables": U_tables,
        "F_tables": F_tables,
        "direct_out": direct_out,
    }


def verify_witness_exhaustive(witness, tt):
    b = witness["b"]
    w = witness["w"]
    T = witness["T"]
    M = 1 << w
    NB = 1 << b
    schedule = witness["schedule"]
    A_mats = witness["A_mats"]
    U_tables = witness["U_tables"]
    F_tables = witness["F_tables"]
    direct_out = witness.get("direct_out")

    for tbl in U_tables:
        if len(tbl) != M or set(tbl) != set(range(M)):
            return False, -1, 0

    comp = list(range(M))
    for tbl in U_tables:
        comp = [tbl[x] for x in comp]
    U_end = [0] * M
    for x, y_val in enumerate(comp):
        U_end[y_val] = x

    A_apply = []
    for k in range(T):
        arr = [0] * NB
        mat = A_mats[k]
        for vec in range(NB):
            out = 0
            for i in range(w):
                bit = 0
                for j in range(b):
                    if mat[i][j] and ((vec >> j) & 1):
                        bit ^= 1
                if bit:
                    out |= 1 << i
            arr[vec] = out
        A_apply.append(arr)

    fail = 0
    total = 0
    for y in range(NB):
        for z in range(NB):
            target = tt[(y << b) | z]
            d_out = 0
            if direct_out is not None:
                for j in range(b):
                    if direct_out["c_y"][j] and ((y >> j) & 1):
                        d_out ^= 1
                    if direct_out["c_z"][j] and ((z >> j) & 1):
                        d_out ^= 1
            for r0 in range(M):
                for o0 in (0, 1):
                    total += 1
                    R = r0
                    O = o0 ^ F_tables[0][R]
                    for k in range(T):
                        vec = y if schedule[k] == "Y" else z
                        R ^= A_apply[k][vec]
                        if k < T - 1:
                            O ^= F_tables[k + 1][R]
                            R = U_tables[k][R]
                    R = U_end[R]
                    O ^= d_out
                    if R != r0 or O != (o0 ^ target):
                        fail += 1
    return (fail == 0), fail, total


def solve_cnf_kissat(cnf, meta, timeout_sec=60, drat_path=None):
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="n11_f2cal_") as td:
        cnf_path = os.path.join(td, "inst.cnf")
        cnf.write_dimacs(cnf_path)
        cmd = [KISSAT_PATH, "-q"]
        if timeout_sec is not None:
            cmd.append(f"--time={int(timeout_sec)}")
        cmd.append(cnf_path)
        if drat_path is not None:
            cmd.append(drat_path)
        t_gen = time.perf_counter() - t0
        t1 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=(timeout_sec + 30) if timeout_sec is not None else None,
        )
        t_solve = time.perf_counter() - t1

    rc = proc.returncode
    res = {
        "nvars": cnf.nvars,
        "nclauses": len(cnf.clauses),
        "encode_sec": round(t_gen, 4),
        "solve_sec": round(t_solve, 4),
        "returncode": rc,
    }
    if rc == 10:
        model = set()
        for line in proc.stdout.splitlines():
            if line.startswith("v "):
                for tok in line.split()[1:]:
                    lit = int(tok)
                    if lit > 0:
                        model.add(lit)
        res["status"] = "SAT"
        res["witness"] = extract_witness(model, meta)
    elif rc == 20:
        res["status"] = "UNSAT"
        res["witness"] = None
    else:
        res["status"] = "TIMEOUT" if rc == 0 else f"ERR_{rc}"
        res["witness"] = None
    return res
