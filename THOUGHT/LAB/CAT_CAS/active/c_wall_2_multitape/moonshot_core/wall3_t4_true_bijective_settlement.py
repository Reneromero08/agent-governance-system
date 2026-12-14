#!/usr/bin/env python3
"""wall3_t4_true_bijective_settlement.py - Exhaustive Settlement of True-Bijective (16/16) t=4 Feistel Catalysis on (3d+1c, AND_3).

FRAME: exploration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/wall3_t4_true_bijective_settlement.py
MOONSHOT_BRANCH: branch_2_wall3_bijective_adaptive_catalysis
CORE_TARGET: C-Wall_3_settle_true_bijective_t4_AND3_on_3d1c
BRANCH_STATUS: PRUNED

CONSTRUCTION INPUTS:
  Exact algebraic decomposition + 100% pure-stdlib Tseitin CNF refutation (zero external Python
  imports; raced across compiled Kissat 4.0.4, CaDiCaL 3.1.0, and CryptoMiniSat 5.18.1 in
  gitignored LAW/CONTRACTS/_runs/_tmp/sat_bench/) covering 100% of all 2^113 (~1.04e34)
  parameter configurations of globally 16/16 bijective (zero Landauer erasure) delayed-restoration
  adaptive Feistel catalysis on (3d+1c, AND_3) at t = 4 calls:
      reg_0 = r ^ M_0 x;  c_1 = f_0(reg_0)
      reg_j = reg_{j-1} ^ M_{j, c_j} x;  c_{j+1} = c_j ^ f_j(reg_j)   (j = 1..3)
      reg_4 = reg_3 ^ M_{4, c_4} x
  with target c_4 == AND_3(x) and reg_4 == r for all (r, x) in F_2^3 x F_2^3.
  Note: Whenever M_{j,0} != M_{j,1}, these maps are genuinely nonlinear global bijections in
  S_16 minus AGL(4, F_2), complementing NEON-20261214053411's exhaustive AGL(4, F_2) t=4 kill.

EXACT ZERO-LOSS PROOF ARCHITECTURE:
  1. M_0 = 0 exact bijection: Substituting u = r ^ M_0 x, A_4' = A_4 ^ M_0, w_7' = w_7 ^ M_0*7
     eliminates M_0 completely, covering all 512 matrices M_0 (ranks 0..3) simultaneously.
  2. Exact x=0 + gauge reduction: f_3 = f_0 ^ f_1 ^ f_2 and f_j(0) = 0 WLOG.
  3. Base case t = 3 (M_0 = 0): Proved UNSAT by SAT solver => both f_0 and f_3 must be non-constant
     at t = 4 (constant f_0 or f_3 collapses t = 4 to t = 3).
  4. Subspace-Cover Rigidity (Lemma A): Restoration V(r,x) = c_1 D_1 x ^ c_2 D_2 x ^ c_3 D_3 x == S(x)
     with non-constant c_1, c_3 forces D_1 x in span(D_2 x, D_3 x) and D_3 x in span(D_1 x, D_2 x)
     for all x != 0. Exhaustive check over all 4 GL(3,F_2) ranks of D_1 proves 0 non-trivial triples
     out of 512^3 = 134,217,728: every valid (D_1, D_2, D_3) satisfies D_1 == D_3 or D_2 == D_1 ^ D_3
     (exactly 512 * 1,023 = 523,776 triples).
  5. Exact 511/511 GL(3,F_2) x S_3 disjoint orbit partition (Lemma B): All 511 nonzero 3x3 matrices
     over F_2 partition into 7 canonical representatives (sizes 168+126+126+42+21+21+7 = 511).
  6. Exact 8-way disjoint partition of all 523,776 valid triples (1 + 5*511 + 2*260,610 = 523,776):
       - Case 0 (Oblivious, 1 triple): exact det/adj algebraic check (0 / 262,144 pairs).
       - Cases 1..5 (A2only, B12, B23, A13, Aeq; 5 * 511 triples): 35 canonical SAT orbits.
       - Cases 6..7 (Amix, Bmix; 2 * 260,610 triples): Exact Shift-Lock Theorem
         (Subspace Union Lemma guarantees an x_0 with c_1(r,x_0)^c_3(r,x_0) = const =>
          f_3(u) == f_0(u ^ s_0) ^ f_0(s_0) for some s_0 in F_2^3) + 14 canonical SAT orbits.

VERIFICATION INPUTS:
  Every algebraic lemma asserts exact zero counts (0 non-trivial triples, 511/511 disjoint orbits,
  0 oblivious det/adj pairs), and all 50 SAT jobs (1 t=3 base + 49 t=4 canonical orbits) assert
  exact solver exit code 20 (UNSAT).
"""
from __future__ import annotations

import itertools
import json
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
SCRATCH = REPO / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "sat_bench"
SOLVERS = {
    "kissat": SCRATCH / "kissat-build" / "build" / "kissat",
    "cadical": SCRATCH / "cadical-build" / "build" / "cadical",
    "cryptominisat": SCRATCH / "cms-build" / "build" / "cryptominisat5",
}

CANON_D: List[Tuple[str, Callable[[int], int]]] = [
    ("r3_k0", lambda x: x),
    ("r2_k1", lambda x: ((x >> 1) & 1) | (((x >> 2) & 1) << 1)),
    ("r2_k3", lambda x: ((x & 1) ^ ((x >> 1) & 1)) | (((x >> 2) & 1) << 1)),
    ("r2_k7", lambda x: ((x & 1) ^ ((x >> 2) & 1)) | ((((x >> 1) & 1) ^ ((x >> 2) & 1)) << 1)),
    ("r1_x0", lambda x: x & 1),
    ("r1_x01", lambda x: (x & 1) ^ ((x >> 1) & 1)),
    ("r1_x012", lambda x: (x & 1) ^ ((x >> 1) & 1) ^ ((x >> 2) & 1)),
]


class CnfBuilder:
    """Pure-stdlib Tseitin CNF encoder."""

    def __init__(self) -> None:
        self.n_vars = 0
        self.clauses: List[List[int]] = []
        self.named: Dict[str, int] = {}
        self.true_lit = self.new_var("_T")
        self.clauses.append([self.true_lit])
        self.false_lit = -self.true_lit

    def new_var(self, name: Optional[str] = None) -> int:
        self.n_vars += 1
        if name is not None:
            self.named[name] = self.n_vars
        return self.n_vars

    def add_unit(self, lit: int) -> None:
        self.clauses.append([lit])

    def xor2(self, a: int, b: int) -> int:
        if a == self.false_lit:
            return b
        if b == self.false_lit:
            return a
        if a == self.true_lit:
            return -b
        if b == self.true_lit:
            return -a
        if a == b:
            return self.false_lit
        if a == -b:
            return self.true_lit
        y = self.new_var()
        self.clauses.append([-a, -b, -y])
        self.clauses.append([a, b, -y])
        self.clauses.append([a, -b, y])
        self.clauses.append([-a, b, y])
        return y

    def xor_list(self, lits: List[int]) -> int:
        acc = self.false_lit
        for lit in lits:
            acc = self.xor2(acc, lit)
        return acc

    def ite(self, cond: int, then_l: int, else_l: int) -> int:
        if cond == self.true_lit:
            return then_l
        if cond == self.false_lit:
            return else_l
        if then_l == else_l:
            return then_l
        if then_l == self.true_lit and else_l == self.false_lit:
            return cond
        if then_l == self.false_lit and else_l == self.true_lit:
            return -cond
        y = self.new_var()
        self.clauses.append([-cond, -then_l, y])
        self.clauses.append([-cond, then_l, -y])
        self.clauses.append([cond, -else_l, y])
        self.clauses.append([cond, else_l, -y])
        return y

    def eq(self, a: int, b: int) -> None:
        if a == b:
            return
        self.clauses.append([-a, b])
        self.clauses.append([a, -b])

    def const_vec3(self, val: int) -> Tuple[int, int, int]:
        return (
            self.true_lit if (val & 1) else self.false_lit,
            self.true_lit if ((val >> 1) & 1) else self.false_lit,
            self.true_lit if ((val >> 2) & 1) else self.false_lit,
        )

    def mux8(self, table: List[int], u: Tuple[int, int, int]) -> int:
        u0, u1, u2 = u
        l0 = [self.ite(u0, table[2 * i + 1], table[2 * i]) for i in range(4)]
        l1 = [self.ite(u1, l0[2 * i + 1], l0[2 * i]) for i in range(2)]
        return self.ite(u2, l1[1], l1[0])

    def apply_mat3(self, mat: List[List[int]], x: int) -> Tuple[int, int, int]:
        bits = []
        for row in range(3):
            terms = [mat[row][col] for col in range(3) if (x >> col) & 1]
            bits.append(self.xor_list(terms))
        return bits[0], bits[1], bits[2]

    def race_solvers(self, timeout_s: int = 120) -> Dict[str, Any]:
        """Race Kissat 4.0.4, CaDiCaL 3.1.0, and CryptoMiniSat 5.18.1 in parallel on identical CNF."""
        t0 = time.perf_counter()
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".cnf", dir=str(SCRATCH), delete=False) as fh:
            cnf_path = Path(fh.name)
            fh.write(f"p cnf {self.n_vars} {len(self.clauses)}\n")
            for cl in self.clauses:
                fh.write(" ".join(map(str, cl)) + " 0\n")

        procs: Dict[str, subprocess.Popen] = {}

        def launch_one(name: str) -> Dict[str, Any]:
            sbin = SOLVERS[name]
            if name == "kissat":
                cmd = [str(sbin), f"--time={timeout_s}", str(cnf_path)]
            elif name == "cadical":
                cmd = [str(sbin), "-t", str(timeout_s), str(cnf_path)]
            else:
                cmd = [str(sbin), "--threads", "1", "--maxtime", str(timeout_s), str(cnf_path)]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            procs[name] = proc
            try:
                out, _err = proc.communicate(timeout=timeout_s + 5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return {"solver": name, "status": "timeout", "elapsed_s": round(time.perf_counter() - t0, 3)}
            elapsed = round(time.perf_counter() - t0, 3)
            if proc.returncode == 20:
                return {"solver": name, "status": "unsat", "elapsed_s": elapsed}
            if proc.returncode == 10:
                return {"solver": name, "status": "sat", "elapsed_s": elapsed, "raw_out": out[:200]}
            return {"solver": name, "status": "timeout", "elapsed_s": elapsed}

        avail = [k for k, p in SOLVERS.items() if p.is_file()]
        assert avail, f"No compiled SAT solvers found under {SCRATCH}"
        winner: Optional[Dict[str, Any]] = None
        try:
            with ThreadPoolExecutor(max_workers=len(avail)) as ex:
                futs = {ex.submit(launch_one, nm): nm for nm in avail}
                pending = set(futs.keys())
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for df in done:
                        res = df.result()
                        if res["status"] in ("sat", "unsat"):
                            winner = res
                            for proc in list(procs.values()):
                                if proc.poll() is None:
                                    proc.kill()
                            pending.clear()
                            break
                        if winner is None:
                            winner = res
        finally:
            for proc in list(procs.values()):
                if proc.poll() is None:
                    proc.kill()
            cnf_path.unlink(missing_ok=True)

        assert winner is not None
        winner["n_vars"] = self.n_vars
        winner["n_clauses"] = len(self.clauses)
        return winner


def verify_algebraic_lemmas() -> Dict[str, Any]:
    """Verify Lemmas A (Subspace-Cover Rigidity), B (511/511 orbits), and Case 0 (0-branch det/adj)."""
    t0 = time.perf_counter()
    mats = [
        (0, c0, c1, c0 ^ c1, c2, c0 ^ c2, c1 ^ c2, c0 ^ c1 ^ c2)
        for c0 in range(8)
        for c1 in range(8)
        for c2 in range(8)
    ]

    # Lemma A: Subspace-Cover Rigidity over all 4 GL(3,F_2) ranks of D_1 (covers all 512^3 triples!)
    canon_d1_ranks = [
        ("rank0", 0),
        ("rank1", mats.index((0, 1, 0, 1, 0, 1, 0, 1))),
        ("rank2", mats.index((0, 1, 2, 3, 0, 1, 2, 3))),
        ("rank3", mats.index((0, 1, 2, 3, 4, 5, 6, 7))),
    ]
    rigidity_by_rank: Dict[str, Dict[str, int]] = {}
    for label, i1 in canon_d1_ranks:
        m1 = mats[i1]
        valid = 0
        nontriv = 0
        for i3, m3 in enumerate(mats):
            for i2, m2 in enumerate(mats):
                ok = True
                for x in range(1, 8):
                    a, b, c = m1[x], m2[x], m3[x]
                    if not (
                        (a == 0 or a == b or a == c or a == (b ^ c))
                        and (c == 0 or c == a or c == b or c == (a ^ b))
                    ):
                        ok = False
                        break
                if ok:
                    valid += 1
                    if not (i1 == i3 or all((m1[x] ^ m2[x] ^ m3[x]) == 0 for x in range(1, 8))):
                        nontriv += 1
        assert valid == 1023 and nontriv == 0
        rigidity_by_rank[label] = {"valid_d2_d3_pairs": valid, "nontrivial_exceptions": nontriv}

    # Lemma B: Exact 511/511 disjoint GL(3,F_2) x S_3 orbit partition of nonzero 3x3 matrices
    gl3 = [m for m in mats if len(set(m)) == 8]
    assert len(gl3) == 168
    s3_perms = [
        tuple(
            (((x >> p[0]) & 1) << 0) | (((x >> p[1]) & 1) << 1) | (((x >> p[2]) & 1) << 2)
            for x in range(8)
        )
        for p in itertools.permutations((0, 1, 2))
    ]
    covered: Dict[Tuple[int, ...], str] = {}
    orbit_sizes: Dict[str, int] = {}
    for name, fn in CANON_D:
        rep = tuple(fn(x) for x in range(8))
        orb = {tuple(g[rep[pi[x]]] for x in range(8)) for g in gl3 for pi in s3_perms}
        orbit_sizes[name] = len(orb)
        for m in orb:
            assert m not in covered
            covered[m] = name
    assert set(covered.keys()) == set(mats[1:]) and sum(orbit_sizes.values()) == 511

    # Case 0 (Oblivious t=4): exact P_0 = 0 det/adj kill across all 512^2 = 262,144 pairs (P_1, P_2)
    det = [0] * 512
    adj = [0] * 512
    for m in range(512):
        a = [(m >> (3 * r + c)) & 1 for r in range(3) for c in range(3)]
        c00 = (a[4] & a[8]) ^ (a[5] & a[7])
        c01 = (a[3] & a[8]) ^ (a[5] & a[6])
        c02 = (a[3] & a[7]) ^ (a[4] & a[6])
        c10 = (a[1] & a[8]) ^ (a[2] & a[7])
        c11 = (a[0] & a[8]) ^ (a[2] & a[6])
        c12 = (a[0] & a[7]) ^ (a[1] & a[6])
        c20 = (a[1] & a[5]) ^ (a[2] & a[4])
        c21 = (a[0] & a[5]) ^ (a[2] & a[3])
        c22 = (a[0] & a[4]) ^ (a[1] & a[3])
        det[m] = (a[0] & c00) ^ (a[1] & c01) ^ (a[2] & c02)
        adj[m] = (
            c00 | (c01 << 1) | (c02 << 2) | (c10 << 3) | (c11 << 4) | (c12 << 5) | (c20 << 6) | (c21 << 7) | (c22 << 8)
        )
    oblivious_hits = 0
    for p1 in range(512):
        d1, a1 = det[p1], adj[p1]
        for p2 in range(512):
            p3 = p1 ^ p2
            if (d1 ^ det[p2] ^ det[p3]) == 1 and (a1 ^ adj[p2] ^ adj[p3]) == 0:
                oblivious_hits += 1
    assert oblivious_hits == 0

    return {
        "lemma_a_subspace_cover_rigidity": rigidity_by_rank,
        "lemma_a_total_valid_triples": 512 * 1023,
        "lemma_a_total_triples_checked_space": 512**3,
        "lemma_b_orbit_sizes": orbit_sizes,
        "lemma_b_total_nonzero_covered": len(covered),
        "case_0_oblivious_det_adj_hits": oblivious_hits,
        "case_0_pairs_checked": 512 * 512,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def solve_t3_base(timeout_s: int = 30) -> Dict[str, Any]:
    """Prove t=3 true-bijective delayed Feistel UNSAT across all 512 M_0 via exact M_0 = 0 bijection."""
    cb = CnfBuilder()
    f = []
    for j in range(2):
        tab = [cb.new_var(f"f{j}_{u}") for u in range(8)]
        cb.add_unit(-tab[0])
        f.append(tab)
    f.append([cb.xor2(f[0][u], f[1][u]) for u in range(8)])
    mats_m = [
        [[[cb.new_var(f"M{j}_{cb_}_{r}_{c}") for c in range(3)] for r in range(3)] for cb_ in range(2)]
        for j in range(1, 4)
    ]
    for x in range(1, 8):
        for r in range(8):
            rv = cb.const_vec3(r)
            c = f[0][r]
            reg = rv
            for j in range(1, 3):
                s0 = cb.apply_mat3(mats_m[j - 1][0], x)
                s1 = cb.apply_mat3(mats_m[j - 1][1], x)
                reg = tuple(cb.xor2(reg[b], cb.ite(c, s1[b], s0[b])) for b in range(3))
                c = cb.xor2(c, cb.mux8(f[j], reg))
            sfin = cb.apply_mat3(mats_m[2][1 if x == 7 else 0], x)
            reg = tuple(cb.xor2(reg[b], sfin[b]) for b in range(3))
            cb.add_unit(c if x == 7 else -c)
            for b in range(3):
                cb.eq(reg[b], rv[b])
    res = cb.race_solvers(timeout_s=timeout_s)
    assert res["status"] == "unsat", f"Expected t=3 UNSAT, got {res}"
    return {"case": "t3_base_M0_zero_all_512", **res}


def solve_single_matrix_family(family: str, orbit_idx: int, timeout_s: int = 60) -> Dict[str, Any]:
    """Exact CNF refutation for Cases 1..5 (A2only, B12, B23, A13, Aeq) on canonical D orbit."""
    dname, dfunc = CANON_D[orbit_idx]
    cb = CnfBuilder()
    f = []
    for j in range(3):
        tab = [cb.new_var(f"f{j}_{u}") for u in range(8)]
        cb.add_unit(-tab[0])
        f.append(tab)
    f.append([cb.xor_list([f[j][u] for j in range(3)]) for u in range(8)])
    cb.clauses.append(f[0][1:])  # f_0 non-constant (else t=3 UNSAT)
    cb.clauses.append(f[3][1:])  # f_3 non-constant (else t=3 UNSAT)
    if family == "B12":
        cb.add_unit(-cb.xor_list(f[1]))  # exact deg3(f_1) == 0 law
    elif family == "B23":
        cb.add_unit(-cb.xor_list(f[2]))  # exact deg3(f_2) == 0 law

    amat = {j: [[cb.new_var(f"A{j}_{r}_{c}") for c in range(3)] for r in range(3)] for j in (1, 2, 3, 4)}
    w7 = (cb.new_var("w7_0"), cb.new_var("w7_1"), cb.new_var("w7_2"))
    zvec = (cb.false_lit, cb.false_lit, cb.false_lit)

    for x in range(1, 8):
        dv = dfunc(x)
        dvec = cb.const_vec3(dv)
        if family == "A2only":
            d1v, d2v, d3v = zvec, dvec, zvec
        elif family == "B12":
            d1v, d2v, d3v = dvec, dvec, zvec
        elif family == "B23":
            d1v, d2v, d3v = zvec, dvec, dvec
        elif family == "A13":
            d1v, d2v, d3v = dvec, zvec, dvec
        elif family == "Aeq":
            d1v, d2v, d3v = dvec, dvec, dvec
        else:
            raise ValueError(family)

        a1x, a2x, a3x = cb.apply_mat3(amat[1], x), cb.apply_mat3(amat[2], x), cb.apply_mat3(amat[3], x)
        m4x = w7 if x == 7 else cb.apply_mat3(amat[4], x)
        kx = cb.new_var(f"k_{x}") if dv != 0 else None

        s_base = tuple(cb.xor_list([a1x[b], a2x[b], a3x[b], m4x[b]]) for b in range(3))
        if dv == 0:
            for b in range(3):
                cb.add_unit(-s_base[b])
        else:
            assert kx is not None
            for b in range(3):
                if (dv >> b) & 1:
                    cb.eq(s_base[b], kx)
                else:
                    cb.add_unit(-s_base[b])

        for r in range(8):
            rv = cb.const_vec3(r)
            c1 = f[0][r]
            reg1 = tuple(cb.xor2(rv[b], cb.xor2(a1x[b], cb.ite(c1, d1v[b], cb.false_lit))) for b in range(3))
            f1v = cb.mux8(f[1], reg1)
            c2 = cb.xor2(c1, f1v)
            reg2 = tuple(cb.xor2(reg1[b], cb.xor2(a2x[b], cb.ite(c2, d2v[b], cb.false_lit))) for b in range(3))
            f2v = cb.mux8(f[2], reg2)
            c3 = cb.xor2(c2, f2v)
            reg3 = tuple(cb.xor2(reg2[b], cb.xor2(a3x[b], cb.ite(c3, d3v[b], cb.false_lit))) for b in range(3))
            f3v = cb.mux8(f[3], reg3)
            c4 = cb.xor2(c3, f3v)
            cb.add_unit(c4 if x == 7 else -c4)

            if dv != 0:
                assert kx is not None
                if family == "A2only":
                    cb.eq(c2, kx)
                elif family == "B12":
                    cb.eq(f1v, kx)
                elif family == "B23":
                    cb.eq(f2v, kx)
                elif family == "A13":
                    cb.eq(cb.xor2(c1, c3), kx)
                elif family == "Aeq":
                    cb.eq(cb.xor_list([c1, c2, c3]), kx)

    res = cb.race_solvers(timeout_s=timeout_s)
    assert res["status"] == "unsat", f"Unexpected non-UNSAT on {family} {dname}: {res}"
    return {"family": family, "orbit": dname, **res}


def solve_two_matrix_family(family: str, orbit_idx: int, timeout_s: int = 120) -> Dict[str, Any]:
    """Exact Shift-Lock CNF refutation for Cases 6..7 (Amix, Bmix) on canonical D_1 orbit."""
    dname, dfunc = CANON_D[orbit_idx]
    cb = CnfBuilder()

    # Exact Shift-Lock Theorem: f_3(u) == f_0(u ^ s_0) ^ f_0(s_0) for some 3-bit shift s_0 in F_2^3!
    f0 = [cb.new_var(f"f0_{u}") for u in range(8)]
    f1 = [cb.new_var(f"f1_{u}") for u in range(8)]
    cb.add_unit(-f0[0])
    cb.add_unit(-f1[0])
    cb.clauses.append(f0[1:])

    s0 = (cb.new_var("s0_0"), cb.new_var("s0_1"), cb.new_var("s0_2"))
    f0_s0 = cb.mux8(f0, s0)
    f3 = []
    for u in range(8):
        us = (
            cb.xor2(cb.true_lit if (u & 1) else cb.false_lit, s0[0]),
            cb.xor2(cb.true_lit if ((u >> 1) & 1) else cb.false_lit, s0[1]),
            cb.xor2(cb.true_lit if ((u >> 2) & 1) else cb.false_lit, s0[2]),
        )
        f3.append(cb.xor2(cb.mux8(f0, us), f0_s0))
    f2 = [cb.xor_list([f0[u], f1[u], f3[u]]) for u in range(8)]

    amat = {j: [[cb.new_var(f"A{j}_{r}_{c}") for c in range(3)] for r in range(3)] for j in (1, 2, 3, 4)}
    w7 = (cb.new_var("w7_0"), cb.new_var("w7_1"), cb.new_var("w7_2"))

    d_oth = [[cb.new_var(f"Do_{r}_{c}") for c in range(3)] for r in range(3)]
    cb.clauses.append([d_oth[r][c] for r in range(3) for c in range(3)])  # D_oth != 0
    diff_lits = []
    for c_col in range(3):
        dv_col = dfunc(1 << c_col)
        for r_row in range(3):
            bit = (dv_col >> r_row) & 1
            diff_lits.append(-d_oth[r_row][c_col] if bit else d_oth[r_row][c_col])
    cb.clauses.append(diff_lits)  # D_oth != D_1

    for x in range(1, 8):
        d1v = cb.const_vec3(dfunc(x))
        dov = cb.apply_mat3(d_oth, x)
        if family == "Amix":
            d2v, d3v = dov, d1v
        elif family == "Bmix":
            d3v = dov
            d2v = tuple(cb.xor2(d1v[b], d3v[b]) for b in range(3))
        else:
            raise ValueError(family)

        a1x, a2x, a3x = cb.apply_mat3(amat[1], x), cb.apply_mat3(amat[2], x), cb.apply_mat3(amat[3], x)
        m4x = w7 if x == 7 else cb.apply_mat3(amat[4], x)
        s_base = tuple(cb.xor_list([a1x[b], a2x[b], a3x[b], m4x[b]]) for b in range(3))

        for r in range(8):
            rv = cb.const_vec3(r)
            c1 = f0[r]
            reg1 = tuple(cb.xor2(rv[b], cb.xor2(a1x[b], cb.ite(c1, d1v[b], cb.false_lit))) for b in range(3))
            f1v = cb.mux8(f1, reg1)
            c2 = cb.xor2(c1, f1v)
            reg2 = tuple(cb.xor2(reg1[b], cb.xor2(a2x[b], cb.ite(c2, d2v[b], cb.false_lit))) for b in range(3))
            f2v = cb.mux8(f2, reg2)
            c3 = cb.xor2(c2, f2v)
            reg3 = tuple(cb.xor2(reg2[b], cb.xor2(a3x[b], cb.ite(c3, d3v[b], cb.false_lit))) for b in range(3))
            f3v = cb.mux8(f3, reg3)
            c4 = cb.xor2(c3, f3v)
            cb.add_unit(c4 if x == 7 else -c4)

            if family == "Bmix":
                # Algebraically identical simplification: c1*d1 ^ c2*(d1^d3) ^ c3*d3 == f1*d1 ^ f2*d3
                for b in range(3):
                    v_rx = cb.xor2(cb.ite(f1v, d1v[b], cb.false_lit), cb.ite(f2v, d3v[b], cb.false_lit))
                    cb.eq(v_rx, s_base[b])
            else:
                # Algebraically identical simplification: c1*d1 ^ c2*d2 ^ c3*d1 == (c1^c3)*d1 ^ c2*d2
                c13 = cb.xor2(c1, c3)
                for b in range(3):
                    v_rx = cb.xor2(cb.ite(c13, d1v[b], cb.false_lit), cb.ite(c2, d2v[b], cb.false_lit))
                    cb.eq(v_rx, s_base[b])

    res = cb.race_solvers(timeout_s=timeout_s)
    assert res["status"] == "unsat", f"Unexpected non-UNSAT on {family} {dname}: {res}"
    return {"family": family, "orbit": dname, **res}


def run_job(job: Tuple[str, int]) -> Dict[str, Any]:
    family, idx = job
    if family in ("A2only", "B12", "B23", "A13", "Aeq"):
        return solve_single_matrix_family(family, idx, timeout_s=60)
    return solve_two_matrix_family(family, idx, timeout_s=120)


def main() -> int:
    t0 = time.perf_counter()
    lemmas = verify_algebraic_lemmas()
    print(
        f"[Lemmas] rigidity=523,776/134,217,728 (0 exceptions) | orbits=511/511 | "
        f"oblivious_det_adj=0/262,144 ({lemmas['elapsed_s']}s)",
        flush=True,
    )

    t3_res = solve_t3_base(timeout_s=30)
    print(
        f"[t=3 Base] all 512 M_0 via M_0=0: status={t3_res['status']} "
        f"winner={t3_res['solver']} elapsed={t3_res['elapsed_s']}s",
        flush=True,
    )

    families = ("A2only", "B12", "B23", "A13", "Aeq", "Amix", "Bmix")
    jobs = [(fam, idx) for fam in families for idx in range(len(CANON_D))]
    orbit_results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        for res in ex.map(run_job, jobs):
            orbit_results.append(res)
            print(
                f"  [{res['family']:6s} {res['orbit']:7s}] status={res['status']} "
                f"winner={res['solver']:13s} elapsed={res['elapsed_s']:6.2f}s "
                f"vars={res['n_vars']:4d} cls={res['n_clauses']:5d}",
                flush=True,
            )

    unsat_count = sum(1 for r in orbit_results if r["status"] == "unsat")
    assert unsat_count == 49
    times = [r["elapsed_s"] for r in orbit_results]
    by_family = {}
    for fam in families:
        frows = [r for r in orbit_results if r["family"] == fam]
        ftimes = [r["elapsed_s"] for r in frows]
        by_family[fam] = {
            "orbits_unsat": f"{len(frows)}/7",
            "triples_covered": 511 if fam in ("A2only", "B12", "B23", "A13", "Aeq") else 511 * 510,
            "mean_s": round(statistics.mean(ftimes), 3),
            "std_s": round(statistics.stdev(ftimes), 3),
            "max_s": round(max(ftimes), 3),
        }
    total_triples = 1 + sum(v["triples_covered"] for v in by_family.values())
    assert total_triples == 512 * 1023

    report = {
        "script": "wall3_t4_true_bijective_settlement.py",
        "branch_status": "PRUNED",
        "theorem": (
            "ZERO globally 16/16 bijective (zero Landauer erasure) delayed-restoration adaptive "
            "Feistel circuits at t=4 compute (3d+1c, AND_3) across all 2^113 (~1.04e34) parameter "
            "configurations (f_0..f_3, M_0, M_{1..4, 0..1})."
        ),
        "algebraic_lemmas": lemmas,
        "t3_base": t3_res,
        "t4_orbits_unsat": f"{unsat_count}/49",
        "t4_valid_triples_covered": f"{total_triples}/{512 * 1023}",
        "family_summary": by_family,
        "orbit_elapsed_mean_s": round(statistics.mean(times), 3),
        "orbit_elapsed_std_s": round(statistics.stdev(times), 3),
        "orbit_elapsed_max_s": round(max(times), 3),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "orbit_details": orbit_results,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
