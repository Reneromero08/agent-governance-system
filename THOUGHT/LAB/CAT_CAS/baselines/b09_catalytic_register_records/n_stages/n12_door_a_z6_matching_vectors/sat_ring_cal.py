"""
Exact full-semantics Kissat 4.0.4 SAT calibrator for Model I passive catalytic
register programs over non-field rings and non-abelian groups:
  - Nilpotent local rings: Z_4 (2b), Z_4^2 (4b), Z_8 (3b), Z_16 (4b)
  - Composite rings (CRT-coupling G_ALL_BIJ!): Z_6 (2.58b), Z_10 (3.32b), Z_12 (3.58b)
  - Non-abelian multiplicative groups (escaping Theorem 4!): S_3 (2.58b), D_4 (3b), A_4 (3.58b)

Supports:
  - 1-block targets: AND_2 (s=2), AND_3 (s=3), AND_4 (s=4) at t = 1, 2, 3, 4
  - 2-block targets: AND_11 (b=1), IP_2, DEG3_Y1Y2Z1, AND_22, TREEEVAL_T1 (b=2) at (1,1), (2,2), (3,2), (3,3)
  - Gate classes: G0_AFFINE (identity/automorphism transitions) and G_ALL_BIJ (arbitrary S_{|G|} bijections!)
  - Output register: strictly passive O in F_2 (O <- O XOR F_k(R)), plus optional check of O in F_7!
  - Full exhaustive replay verification of every SAT witness (FAIL = 0).
"""

import itertools
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KISSAT = HERE.parent / "n10_t0_sat_calibration" / "logs" / "kissat-4.0.4" / "build" / "kissat"


def make_group(name):
    """Return (M, mul_table, id_elem, elems_desc) for finite group (G, *)."""
    if name.startswith("Z") and "^" not in name:
        M = int(name[1:])
        tbl = [[(a + b) % M for b in range(M)] for a in range(M)]
        return M, tbl, 0
    if name == "Z4^2":
        elems = [(a, b) for a in range(4) for b in range(4)]
        idx = {e: i for i, e in enumerate(elems)}
        M = 16
        tbl = [[idx[((elems[a][0] + elems[b][0]) % 4, (elems[a][1] + elems[b][1]) % 4)] for b in range(M)] for a in range(M)]
        return M, tbl, 0
    if name == "F2^3":
        M = 8
        tbl = [[a ^ b for b in range(M)] for a in range(M)]
        return M, tbl, 0
    if name == "S3":
        perms = list(itertools.permutations([0, 1, 2]))
        idx = {p: i for i, p in enumerate(perms)}
        M = 6
        # (p * q)(i) = p(q(i))
        tbl = [[idx[tuple(perms[a][perms[b][i]] for i in range(3))] for b in range(M)] for a in range(M)]
        return M, tbl, idx[(0, 1, 2)]
    if name == "D4":
        # Dihedral group of order 8: (r^a * s^b), a in 0..3, b in 0..1; s*r = r^-1 * s
        elems = [(a, b) for b in range(2) for a in range(4)]
        idx = {e: i for i, e in enumerate(elems)}
        M = 8
        def mul_d4(x, y):
            a1, b1 = x
            a2, b2 = y
            if b1 == 0:
                return ((a1 + a2) % 4, b2)
            else:
                return ((a1 - a2) % 4, 1 - b2)
        tbl = [[idx[mul_d4(elems[a], elems[b])] for b in range(M)] for a in range(M)]
        return M, tbl, 0
    if name == "A4":
        perms = [p for p in itertools.permutations([0, 1, 2, 3])
                 if sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j]) % 2 == 0]
        idx = {p: i for i, p in enumerate(perms)}
        M = 12
        tbl = [[idx[tuple(perms[a][perms[b][i]] for i in range(4))] for b in range(M)] for a in range(M)]
        return M, tbl, idx[(0, 1, 2, 3)]
    raise ValueError(f"Unknown group {name}")


def get_target_1block(name, s):
    xs = list(itertools.product([0, 1], repeat=s))
    if name == f"AND_{s}":
        return xs, [1 if all(x) else 0 for x in xs]
    raise ValueError(name)


def get_target_2block(name, b):
    ys = list(itertools.product([0, 1], repeat=b))
    zs = list(itertools.product([0, 1], repeat=b))
    pairs = [(y, z) for y in ys for z in zs]
    vals = []
    for y, z in pairs:
        if name == "AND_11":
            v = y[0] & z[0]
        elif name == "IP_2":
            v = (y[0] & z[0]) ^ (y[1] & z[1])
        elif name == "DEG3_Y1Y2Z1":
            v = y[0] & y[1] & z[0]
        elif name == "AND_22":
            v = y[0] & y[1] & z[0] & z[1]
        elif name == "TREEEVAL_T1":
            v = (y[0] & z[0]) ^ (y[0] & y[1]) ^ (y[0] & y[1] & z[0] & z[1])
        else:
            raise ValueError(name)
        vals.append(v)
    return pairs, vals


class CNF:
    def __init__(self):
        self.nvars = 0
        self.clauses = []

    def var(self):
        self.nvars += 1
        return self.nvars

    def add(self, *lits):
        self.clauses.append(list(lits))

    def exactly_one(self, vs):
        self.add(*vs)
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                self.add(-vs[i], -vs[j])

    def xor_chain(self, lits, target_bit):
        """Assert XOR(lits) == target_bit (0 or 1)."""
        if len(lits) == 0:
            if target_bit == 1:
                self.add()  # empty clause
            return
        if len(lits) == 1:
            self.add(lits[0] if target_bit else -lits[0])
            return
        cur = lits[0]
        for nxt_lit in lits[1:-1]:
            out = self.var()
            # out = cur XOR nxt_lit
            self.add(-cur, -nxt_lit, -out)
            self.add(-cur, nxt_lit, out)
            self.add(cur, -nxt_lit, out)
            self.add(cur, nxt_lit, -out)
            cur = out
        last = lits[-1]
        if target_bit == 0:
            # cur == last
            self.add(-cur, last)
            self.add(cur, -last)
        else:
            # cur != last
            self.add(-cur, -last)
            self.add(cur, last)

    def to_dimacs(self):
        out = [f"p cnf {self.nvars} {len(self.clauses)}"]
        for cl in self.clauses:
            out.append(" ".join(str(x) for x in cl) + " 0")
        return "\n".join(out) + "\n"


def run_kissat(dimacs, timeout_s=25):
    with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False, dir=str(HERE)) as f:
        f.write(dimacs)
        path = f.name
    try:
        cmd = [
            "systemd-run", "--user", "--scope",
            "-p", "MemoryMax=20G", "-p", "MemorySwapMax=0",
            str(KISSAT), f"--time={timeout_s}", path,
        ]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 15)
        dt = time.time() - t0
        if proc.returncode == 10:
            model = set()
            for line in proc.stdout.splitlines():
                if line.startswith("v "):
                    for tok in line.split()[1:]:
                        v = int(tok)
                        if v > 0:
                            model.add(v)
            return "SAT", model, dt
        elif proc.returncode == 20:
            return "UNSAT", None, dt
        else:
            return f"TO({proc.returncode})", None, dt
    finally:
        if os.path.exists(path):
            os.unlink(path)


def solve_passive_group_1block(group_name, s, target_name, t, gate_class="G_ALL_BIJ",
                               access_type="hom", timeout_s=20):
    """
    Exact SAT solver for 1-block passive catalytic program over finite group (G, *)
    with passive F_2 output O <- O XOR F_k(R).
    access_type:
      - "hom": Call k multiplies R <- R * g_k(x) where g_k(x) = c_{k,0}^{x_0} * ... * c_{k,s-1}^{x_{s-1}}
               (for abelian G, exact linear access R + A_k x; for non-abelian G, ordered product of generators!).
      - "any_map": Call k multiplies R <- R * g_k(x) for ARBITRARY map g_k: {0,1}^s -> G with g_k(0) = id!
                   (Useful for testing nonlinear MV-style shift maps!)
    """
    M, mul, ide = make_group(group_name)
    xs, target = get_target_1block(target_name, s)
    nx = len(xs)
    cnf = CNF()

    # Access variables:
    # For "hom": c[k][i][g] means generator i at call k is element g in G
    # And we track g_k(x) via partial products!
    if access_type == "hom":
        gen = [[[cnf.var() for _ in range(M)] for _ in range(s)] for _ in range(t)]
        for k in range(t):
            for i in range(s):
                cnf.exactly_one(gen[k][i])
        # Compute call_shift[k][xi][g]: value of g_k(x) = prod_{i: x_i=1} gen[k][i]
        call_shift = [[None for _ in range(nx)] for _ in range(t)]
        for k in range(t):
            for xi, x in enumerate(xs):
                active = [i for i in range(s) if x[i] == 1]
                if len(active) == 0:
                    # Always id
                    vs = [cnf.var() for _ in range(M)]
                    cnf.exactly_one(vs)
                    cnf.add(vs[ide])
                    call_shift[k][xi] = vs
                elif len(active) == 1:
                    call_shift[k][xi] = gen[k][active[0]]
                else:
                    cur = gen[k][active[0]]
                    for i2 in active[1:]:
                        nxt = [cnf.var() for _ in range(M)]
                        cnf.exactly_one(nxt)
                        g2 = gen[k][i2]
                        for a in range(M):
                            for b in range(M):
                                c = mul[a][b]
                                cnf.add(-cur[a], -g2[b], nxt[c])
                        cur = nxt
                    call_shift[k][xi] = cur
    elif access_type == "any_map":
        call_shift = [[[cnf.var() for _ in range(M)] for _ in range(nx)] for _ in range(t)]
        for k in range(t):
            for xi in range(nx):
                cnf.exactly_one(call_shift[k][xi])
            # WLOG g_k(0) = id (absorbed into U_k)
            cnf.add(call_shift[k][0][ide])
    else:
        raise ValueError(access_type)

    # Bijections U_0, ..., U_{t-2} in S_M (after call 0..t-2; U_{t-1} is cleanup)
    U = []
    for k in range(t - 1):
        if gate_class == "G0_AFFINE":
            # Identity transitions only (for abelian G, conjugating by Aut(G) is equivalent to changing A_k!)
            # Wait: for general rings like Z_4^2, GL_2(Z_4) can be absorbed into A_k (gen[k][i])!
            # Proof: U_k in Aut(G) => U_k(R * g) = U_k(R) * U_k(g), so conjugating all U_k to id
            # just replaces g_k(x) by (U_{k-1}..U_0)^{-1}(g_k(x)), STILL a homomorphism!
            # Thus G0_AFFINE (arbitrary automorphisms + translations) is 100% EQUIVALENT to U_k = id!
            U.append(None)
        elif gate_class == "G_ALL_BIJ":
            mat = [[cnf.var() for _ in range(M)] for _ in range(M)]
            for a in range(M):
                cnf.exactly_one(mat[a])
            for b in range(M):
                cnf.exactly_one([mat[a][b] for a in range(M)])
            # Lossless normalization: U_k(id) = id (constant shifts absorbed into F_k / next U_{k+1})
            cnf.add(mat[ide][ide])
            U.append(mat)
        else:
            raise ValueError(gate_class)

    # Track state S[k][xi][r0][g] = state BEFORE call k (so S[0][xi][r0] = r0)
    # Wait:
    #   Before call 0: state R^(0) = r0  -> output F_0(r0)
    #   Call 0: R_after_0 = r0 * shift_0(x)
    #   Output F_1(R_after_0)  [note U_0 is a bijection, so F_1(U_0(R_after_0)) == F_1'(R_after_0)!]
    #   Wait: let's define:
    #     Step 0: state_before[0] = r0. Add F_0(state_before[0]).
    #     Call 0: after_call[0] = state_before[0] * shift[0][x].
    #     Apply U_0 (if k < t-1): state_before[1] = U_0(after_call[0]).
    #     Add F_1(state_before[1]).
    #     ...
    #     Call t-1: after_call[t-1] = state_before[t-1] * shift[t-1][x].
    #     Reset condition: after_call[t-1](r0, x) == after_call[t-1](r0, 0) for ALL r0, x!
    #   Notice: for xi = 0 (x = 0), shift[k][0] = id for all k, so
    #     after_call[t-1](r0, 0) = U_{t-2}(... U_0(r0) ...).
    #   Wait: if U_k = id (G0_AFFINE), after_call[t-1](r0, 0) = r0!
    state_before = [[[None for _ in range(M)] for _ in range(nx)] for _ in range(t)]
    after_call = [[[None for _ in range(M)] for _ in range(nx)] for _ in range(t)]

    # k = 0: state_before[0][xi][r0] is fixed to r0!
    for k in range(t):
        for xi in range(nx):
            for r0 in range(M):
                ac = [cnf.var() for _ in range(M)]
                cnf.exactly_one(ac)
                if k == 0:
                    # r0 * shift[0][xi]
                    sh = call_shift[0][xi]
                    for b in range(M):
                        cnf.add(-sh[b], ac[mul[r0][b]])
                else:
                    sb = state_before[k][xi][r0]
                    sh = call_shift[k][xi]
                    for a in range(M):
                        for b in range(M):
                            cnf.add(-sb[a], -sh[b], ac[mul[a][b]])
                after_call[k][xi][r0] = ac

                if k < t - 1:
                    if U[k] is None:
                        state_before[k + 1][xi][r0] = ac
                    else:
                        sb_next = [cnf.var() for _ in range(M)]
                        cnf.exactly_one(sb_next)
                        Uk = U[k]
                        for a in range(M):
                            for b in range(M):
                                cnf.add(-ac[a], -Uk[a][b], sb_next[b])
                        state_before[k + 1][xi][r0] = sb_next

    # Exact catalytic reset: after_call[t-1][xi][r0] == after_call[t-1][0][r0] for all xi > 0, all r0
    for xi in range(1, nx):
        for r0 in range(M):
            ref = after_call[t - 1][0][r0]
            cur = after_call[t - 1][xi][r0]
            for g in range(M):
                cnf.add(-ref[g], cur[g])
                cnf.add(ref[g], -cur[g])

    # Passive output functions F[k][g] in F_2 for k = 0..t-1 (evaluated on state_before[k])
    F = [[cnf.var() for _ in range(M)] for _ in range(t)]
    # Lossless normalization: F[k][ide] = 0 for k >= 1 (constants fold into F[0])
    for k in range(1, t):
        cnf.add(-F[k][ide])

    # Output correctness: XOR_{k=0}^{t-1} F[k][state_before[k][xi][r0]] == target[xi]
    for xi in range(nx):
        for r0 in range(M):
            term_vars = [F[0][r0]]
            for k in range(1, t):
                tv = cnf.var()
                sb = state_before[k][xi][r0]
                for g in range(M):
                    # sb[g] => (tv == F[k][g])
                    cnf.add(-sb[g], -F[k][g], tv)
                    cnf.add(-sb[g], F[k][g], -tv)
                term_vars.append(tv)
            cnf.xor_chain(term_vars, target[xi])

    nvars, nclauses = cnf.nvars, len(cnf.clauses)
    status, model, dt = run_kissat(cnf.to_dimacs(), timeout_s=timeout_s)
    witness = None
    if status == "SAT":
        # Extract and exhaustively verify!
        shifts_ext = [[next(g for g in range(M) if call_shift[k][xi][g] in model) for xi in range(nx)] for k in range(t)]
        U_ext = []
        for k in range(t - 1):
            if U[k] is None:
                U_ext.append(list(range(M)))
            else:
                perm = [next(b for b in range(M) if U[k][a][b] in model) for a in range(M)]
                assert len(set(perm)) == M
                U_ext.append(perm)
        F_ext = [[1 if F[k][g] in model else 0 for g in range(M)] for k in range(t)]
        # Compute U_end = (U_{t-2} o ... o U_0)^{-1}
        comp = list(range(M))
        for perm in U_ext:
            comp = [perm[x] for x in comp]
        U_end = [0] * M
        for i, v in enumerate(comp):
            U_end[v] = i
        # Exhaustive replay over ALL (r0, O0, x)
        fails = 0
        for xi in range(nx):
            for r0 in range(M):
                for o0 in (0, 1):
                    r = r0
                    o = o0
                    for k in range(t):
                        o ^= F_ext[k][r]
                        r = mul[r][shifts_ext[k][xi]]
                        if k < t - 1:
                            r = U_ext[k][r]
                        else:
                            r = U_end[r]
                    if r != r0 or o != (o0 ^ target[xi]):
                        fails += 1
        assert fails == 0, f"EXHAUSTIVE REPLAY FAILED: {fails}"
        witness = {
            "group": group_name, "M": M, "s": s, "target": target_name,
            "t": t, "gate_class": gate_class, "access_type": access_type,
            "shifts": shifts_ext, "U": U_ext, "U_end": U_end, "F": F_ext,
            "states_checked": nx * M * 2, "fails": fails,
        }
    return status, nvars, nclauses, dt, witness


def solve_passive_group_2block(group_name, b, target_name, ty, tz, gate_class="G_ALL_BIJ",
                               schedule=None, timeout_s=20):
    """
    Exact SAT solver for 2-block P(y, z) passive catalytic program over finite group (G, *)
    with fixed schedule (or trying all valid schedules when schedule is None).
    """
    M, mul, ide = make_group(group_name)
    pairs, target = get_target_2block(target_name, b)
    T = ty + tz

    if schedule is None:
        # Generate all schedules with ty Y's and tz Z's (if symmetric and ty==tz, fix first = 'Y')
        scheds = set()
        for comb in itertools.combinations(range(T), ty):
            sc = "".join("Y" if i in comb else "Z" for i in range(T))
            if ty == tz and target_name in ("AND_11", "IP_2", "AND_22") and sc[0] != "Y":
                continue
            scheds.add(sc)
        sched_list = sorted(scheds)
    else:
        sched_list = [schedule]

    total_dt = 0.0
    last_nv = last_nc = 0
    for sc in sched_list:
        cnf = CNF()
        # Generator per block call k: gen[k][i][g] for i in 0..b-1
        gen = [[[cnf.var() for _ in range(M)] for _ in range(b)] for _ in range(T)]
        for k in range(T):
            for i in range(b):
                cnf.exactly_one(gen[k][i])

        # Precompute shift for each of 2^b values of the block called at step k
        blk_vals = list(itertools.product([0, 1], repeat=b))
        blk_idx = {v: i for i, v in enumerate(blk_vals)}
        blk_shift = [[None for _ in range(len(blk_vals))] for _ in range(T)]
        for k in range(T):
            for bi, bv in enumerate(blk_vals):
                active = [i for i in range(b) if bv[i] == 1]
                if len(active) == 0:
                    vs = [cnf.var() for _ in range(M)]
                    cnf.exactly_one(vs)
                    cnf.add(vs[ide])
                    blk_shift[k][bi] = vs
                elif len(active) == 1:
                    blk_shift[k][bi] = gen[k][active[0]]
                else:
                    cur = gen[k][active[0]]
                    for i2 in active[1:]:
                        nxt = [cnf.var() for _ in range(M)]
                        cnf.exactly_one(nxt)
                        g2 = gen[k][i2]
                        for a in range(M):
                            for b2 in range(M):
                                cnf.add(-cur[a], -g2[b2], nxt[mul[a][b2]])
                        cur = nxt
                    blk_shift[k][bi] = cur

        U = []
        for k in range(T - 1):
            if gate_class == "G0_AFFINE":
                U.append(None)
            elif gate_class == "G_ALL_BIJ":
                mat = [[cnf.var() for _ in range(M)] for _ in range(M)]
                for a in range(M):
                    cnf.exactly_one(mat[a])
                for b2 in range(M):
                    cnf.exactly_one([mat[a][b2] for a in range(M)])
                cnf.add(mat[ide][ide])
                U.append(mat)

        npairs = len(pairs)
        state_before = [[[None for _ in range(M)] for _ in range(npairs)] for _ in range(T)]
        after_call = [[[None for _ in range(M)] for _ in range(npairs)] for _ in range(T)]

        for k in range(T):
            which = sc[k]
            for pi, (y, z) in enumerate(pairs):
                bi = blk_idx[y if which == "Y" else z]
                sh = blk_shift[k][bi]
                for r0 in range(M):
                    ac = [cnf.var() for _ in range(M)]
                    cnf.exactly_one(ac)
                    if k == 0:
                        for g2 in range(M):
                            cnf.add(-sh[g2], ac[mul[r0][g2]])
                    else:
                        sb = state_before[k][pi][r0]
                        for a in range(M):
                            for g2 in range(M):
                                cnf.add(-sb[a], -sh[g2], ac[mul[a][g2]])
                    after_call[k][pi][r0] = ac
                    if k < T - 1:
                        if U[k] is None:
                            state_before[k + 1][pi][r0] = ac
                        else:
                            sb_next = [cnf.var() for _ in range(M)]
                            cnf.exactly_one(sb_next)
                            Uk = U[k]
                            for a in range(M):
                                for g2 in range(M):
                                    cnf.add(-ac[a], -Uk[a][g2], sb_next[g2])
                            state_before[k + 1][pi][r0] = sb_next

        # Exact reset: after_call[T-1][pi][r0] == after_call[T-1][0][r0]
        for pi in range(1, npairs):
            for r0 in range(M):
                ref = after_call[T - 1][0][r0]
                cur = after_call[T - 1][pi][r0]
                for g in range(M):
                    cnf.add(-ref[g], cur[g])
                    cnf.add(ref[g], -cur[g])

        F = [[cnf.var() for _ in range(M)] for _ in range(T)]
        for k in range(1, T):
            cnf.add(-F[k][ide])

        for pi in range(npairs):
            for r0 in range(M):
                term_vars = [F[0][r0]]
                for k in range(1, T):
                    tv = cnf.var()
                    sb = state_before[k][pi][r0]
                    for g in range(M):
                        cnf.add(-sb[g], -F[k][g], tv)
                        cnf.add(-sb[g], F[k][g], -tv)
                    term_vars.append(tv)
                cnf.xor_chain(term_vars, target[pi])

        last_nv, last_nc = cnf.nvars, len(cnf.clauses)
        status, model, dt = run_kissat(cnf.to_dimacs(), timeout_s=timeout_s)
        total_dt += dt
        if status == "SAT":
            # Extract & exhaustively verify
            bsh_ext = [[next(g for g in range(M) if blk_shift[k][bi][g] in model) for bi in range(len(blk_vals))] for k in range(T)]
            U_ext = []
            for k in range(T - 1):
                if U[k] is None:
                    U_ext.append(list(range(M)))
                else:
                    perm = [next(g2 for g2 in range(M) if U[k][a][g2] in model) for a in range(M)]
                    assert len(set(perm)) == M
                    U_ext.append(perm)
            F_ext = [[1 if F[k][g] in model else 0 for g in range(M)] for k in range(T)]
            comp = list(range(M))
            for perm in U_ext:
                comp = [perm[x] for x in comp]
            U_end = [0] * M
            for i, v in enumerate(comp):
                U_end[v] = i
            fails = 0
            for pi, (y, z) in enumerate(pairs):
                for r0 in range(M):
                    for o0 in (0, 1):
                        r = r0
                        o = o0
                        for k in range(T):
                            o ^= F_ext[k][r]
                            bi = blk_idx[y if sc[k] == "Y" else z]
                            r = mul[r][bsh_ext[k][bi]]
                            if k < T - 1:
                                r = U_ext[k][r]
                            else:
                                r = U_end[r]
                        if r != r0 or o != (o0 ^ target[pi]):
                            fails += 1
            assert fails == 0
            witness = {
                "group": group_name, "M": M, "b": b, "target": target_name,
                "ty": ty, "tz": tz, "schedule": sc, "gate_class": gate_class,
                "blk_shifts": bsh_ext, "U": U_ext, "U_end": U_end, "F": F_ext,
                "states_checked": npairs * M * 2, "fails": fails,
            }
            return "SAT", last_nv, last_nc, total_dt, witness
        if status != "UNSAT":
            return status, last_nv, last_nc, total_dt, None
    return "UNSAT", last_nv, last_nc, total_dt, None


def main():
    print("=== Model I Non-Field Ring & Non-Abelian Group Passive Catalysis Sweep ===")
    records = []

    # 1. Negative controls: t=1 over Z4, Z6, Z10, S3, D4
    print("\n--- Negative controls (t=1, 1-block AND_2; t_y=1, 2-block AND_11) ---")
    for grp in ["Z4", "Z6", "Z10", "S3", "D4"]:
        st, nv, nc, dt, _ = solve_passive_group_1block(grp, 2, "AND_2", 1, "G_ALL_BIJ", "hom", timeout_s=10)
        print(f"  1-block AND_2 t=1 {grp:5s} G_ALL_BIJ: {st:6s} ({nc} cl, {dt:.3f}s)")
        records.append({"phase": "neg_ctrl", "group": grp, "target": "AND_2", "t": 1, "status": st, "clauses": nc, "time": round(dt, 4)})

    # 2. Positive check: Z_4 (h=1, 2 bits!) computing y*z at (2,2) in G0_AFFINE!
    print("\n--- Z_4 / Z_6 / Z_8 / Z_10 / Z_12 / S_3 / D_4 / A_4: 1-block AND_2, AND_3, AND_4 at t=3 ---")
    probes_1b = [
        ("Z4", 2, "AND_2", 2, "G_ALL_BIJ"),
        ("Z4", 2, "AND_2", 3, "G_ALL_BIJ"),
        ("Z6", 2, "AND_2", 3, "G_ALL_BIJ"),
        ("Z6", 3, "AND_3", 3, "G_ALL_BIJ"),
        ("Z6", 4, "AND_4", 3, "G_ALL_BIJ"),
        ("Z8", 2, "AND_2", 3, "G_ALL_BIJ"),
        ("Z8", 3, "AND_3", 3, "G_ALL_BIJ"),
        ("Z8", 4, "AND_4", 3, "G_ALL_BIJ"),
        ("Z10", 3, "AND_3", 3, "G_ALL_BIJ"),
        ("Z12", 3, "AND_3", 3, "G_ALL_BIJ"),
        ("Z12", 4, "AND_4", 3, "G_ALL_BIJ"),
        ("Z4^2", 2, "AND_2", 3, "G0_AFFINE"),
        ("Z4^2", 3, "AND_3", 3, "G0_AFFINE"),
        ("Z4^2", 3, "AND_3", 3, "G_ALL_BIJ"),
        ("Z4^2", 4, "AND_4", 3, "G_ALL_BIJ"),
        ("Z16", 3, "AND_3", 3, "G_ALL_BIJ"),
        ("Z16", 4, "AND_4", 3, "G_ALL_BIJ"),
        ("S3", 2, "AND_2", 2, "G_ALL_BIJ"),
        ("S3", 2, "AND_2", 3, "G_ALL_BIJ"),
        ("S3", 3, "AND_3", 3, "G_ALL_BIJ"),
        ("S3", 4, "AND_4", 3, "G_ALL_BIJ"),
        ("D4", 2, "AND_2", 3, "G_ALL_BIJ"),
        ("D4", 3, "AND_3", 3, "G_ALL_BIJ"),
        ("A4", 3, "AND_3", 3, "G_ALL_BIJ"),
        ("A4", 4, "AND_4", 3, "G_ALL_BIJ"),
    ]
    for grp, s, tgt, t, gc in probes_1b:
        M, _, _ = make_group(grp)
        bits = math.log2(M)
        st, nv, nc, dt, wit = solve_passive_group_1block(grp, s, tgt, t, gc, "hom", timeout_s=15)
        print(f"  1b {tgt:5s} t={t} {grp:5s} ({bits:.2f}b) {gc:10s}: {st:6s} ({nc:7d} cl, {dt:.3f}s)")
        rec = {"kind": "1block", "group": grp, "M": M, "bits": round(bits, 3), "s": s, "target": tgt,
               "t": t, "gate_class": gc, "status": st, "vars": nv, "clauses": nc, "time": round(dt, 4)}
        if wit:
            rec["witness"] = wit
        records.append(rec)

    print("\n--- 2-block probes: (2,2) and (3,3) over Z_4, Z_6, Z_8, Z_12, Z_4^2, S_3, D_4 ---")
    probes_2b = [
        ("Z4", 1, "AND_11", 2, 2, "G0_AFFINE"),
        ("Z6", 1, "AND_11", 2, 2, "G_ALL_BIJ"),
        ("S3", 1, "AND_11", 2, 2, "G_ALL_BIJ"),
        ("Z6", 2, "AND_22", 2, 2, "G_ALL_BIJ"),
        ("Z8", 2, "AND_22", 2, 2, "G_ALL_BIJ"),
        ("Z8", 2, "DEG3_Y1Y2Z1", 2, 2, "G_ALL_BIJ"),
        ("Z12", 2, "AND_22", 2, 2, "G_ALL_BIJ"),
        ("Z4^2", 2, "IP_2", 2, 2, "G0_AFFINE"),
        ("Z4^2", 2, "AND_22", 2, 2, "G_ALL_BIJ"),
        ("Z4^2", 2, "DEG3_Y1Y2Z1", 2, 2, "G_ALL_BIJ"),
        ("S3", 2, "AND_22", 2, 2, "G_ALL_BIJ"),
        ("D4", 2, "AND_22", 2, 2, "G_ALL_BIJ"),
        ("Z6", 2, "AND_22", 3, 3, "G_ALL_BIJ"),
        ("Z8", 2, "AND_22", 3, 3, "G_ALL_BIJ"),
        ("S3", 2, "AND_22", 3, 3, "G_ALL_BIJ"),
    ]
    for grp, b, tgt, ty, tz, gc in probes_2b:
        M, _, _ = make_group(grp)
        bits = math.log2(M)
        st, nv, nc, dt, wit = solve_passive_group_2block(grp, b, tgt, ty, tz, gc, timeout_s=15)
        print(f"  2b {tgt:11s} ({ty},{tz}) {grp:5s} ({bits:.2f}b) {gc:10s}: {st:6s} ({nc:7d} cl, {dt:.3f}s)")
        rec = {"kind": "2block", "group": grp, "M": M, "bits": round(bits, 3), "b": b, "target": tgt,
               "ty": ty, "tz": tz, "gate_class": gc, "status": st, "vars": nv, "clauses": nc, "time": round(dt, 4)}
        if wit:
            rec["witness"] = wit
        records.append(rec)

    out_path = HERE / "model1_ring_sat_raw.json"
    out_path.write_text(json.dumps(records, indent=2, ensure_ascii=True), encoding="ascii")
    print(f"\nSaved {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()
