"""Exact SAT/UNSAT settlement of strict reversible 1-clean-bit t=4 catalysis on (3d+1c, AND_3).

FRAME: exploration
CARRIER: catalytic_tape
REPRO: python -B wall3_t4_exact_reversible_solver.py
MOONSHOT_BRANCH: branch_2_wall3_t4_reversible_settlement
CORE_TARGET: C-Wall_3_settle_strict_reversible_t4_AND3_on_3d1c
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact bit-level Boolean + CDCL SAT/UNSAT settlement of the t=4 conservation cliff

Uses direct 9-Boolean 3x3 GF(2) matrix variables (eliminating BitVec/linearity overhead) plus
exact symmetry breaking (f0(0) = False) and Z3 Tseitin-CNF bit-blasting routed to CaDiCaL/Kissat
(with pure-Z3 fallback) to decisively settle the two open t=4 regimes from wall3_t4_results.json:
  1. Strict reversible 1-clean-bit adaptive t=4:
       Call 0: c1 = f0(r ^ M0*x)  (with M0 = I, and also tested with M0 completely free!)
       Call j=1..3: c_{j+1} = c_j ^ f_j(r ^ M_{j, c_j}*x)  (exact reversible toggle so c_j is
       recoverable from (u_j, c_{j+1}) to uncompute M_{j, c_j}*x and restore dirty r byte-exact!)
       Target: c4 == AND_3(x) for all 64 pairs (r, x) in F_2^3 x F_2^3.
  2. Oblivious linear-in-x with arbitrary nonlinear 1-bit state machine H_j(u_j, c_j) at t=4:
       M_{j, 0} == M_{j, 1} for j=1..3, M0 = I, arbitrary non-reversible H_j: F_2^3 x F_2 -> F_2.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import z3

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
SAT_BENCH = REPO / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "sat_bench"


def find_cdcl_solver() -> tuple[str, Path] | None:
    for name, rel in (
        ("cadical", "cadical-build/build/cadical"),
        ("kissat", "kissat-build/build/kissat"),
    ):
        p = SAT_BENCH / rel
        if p.exists():
            return name, p
    return None


def xor_list(bs: list) -> z3.BoolRef:
    acc = z3.BoolVal(False)
    for b in bs:
        acc = z3.Xor(acc, b)
    return acc


def apply_mat_bool(M, x: int) -> tuple[z3.BoolRef, z3.BoolRef, z3.BoolRef]:
    """Compute 3-bit vector M * x over F_2 where M is 3x3 list of z3.Bool."""
    bits = []
    for row in range(3):
        terms = [M[row][col] for col in range(3) if (x >> col) & 1]
        bits.append(xor_list(terms) if terms else z3.BoolVal(False))
    return bits[0], bits[1], bits[2]


def xor_const_3(r: int, v: tuple[z3.BoolRef, z3.BoolRef, z3.BoolRef]):
    return tuple(z3.Not(v[i]) if ((r >> i) & 1) else v[i] for i in range(3))


def mux8(table: list[z3.BoolRef], u: tuple[z3.BoolRef, z3.BoolRef, z3.BoolRef]) -> z3.BoolRef:
    """8-to-1 Boolean mux indexing table[u0 + 2*u1 + 4*u2]."""
    u0, u1, u2 = u
    l0 = [z3.If(u0, table[2 * i + 1], table[2 * i]) for i in range(4)]
    l1 = [z3.If(u1, l0[2 * i + 1], l0[2 * i]) for i in range(2)]
    return z3.If(u2, l1[1], l1[0])


def solve_goal_with_cdcl_or_z3(goal: z3.Goal, named_vars: dict[str, z3.BoolRef], timeout_s: int = 45) -> dict:
    """Bit-blast Boolean z3.Goal to DIMACS via Tseitin and solve with CaDiCaL/Kissat (or Z3 fallback)."""
    t0 = time.perf_counter()
    cdcl = find_cdcl_solver()
    if cdcl is not None:
        sname, sbin = cdcl
        tactic = z3.Then("simplify", "tseitin-cnf")
        subgoals = tactic(goal)
        assert len(subgoals) == 1
        cnf_goal = subgoals[0]
        # Map every Z3 Boolean atom to a 1-based DIMACS variable
        var_to_id: dict[str, int] = {}
        id_to_name: dict[int, str] = {}
        clauses: list[list[int]] = []

        def get_id(atom: z3.ExprRef) -> int:
            key = atom.sexpr()
            if key not in var_to_id:
                vid = len(var_to_id) + 1
                var_to_id[key] = vid
                id_to_name[vid] = key
            return var_to_id[key]

        def lit(e: z3.ExprRef) -> int:
            if z3.is_not(e):
                return -get_id(e.arg(0))
            return get_id(e)

        unsat_trivial = False
        for c in cnf_goal:
            if z3.is_false(c):
                unsat_trivial = True
                break
            if z3.is_true(c):
                continue
            if z3.is_or(c):
                clauses.append([lit(arg) for arg in c.children()])
            else:
                clauses.append([lit(c)])

        if unsat_trivial:
            return {"solver": f"{sname}_trivial", "status": "unsat", "elapsed_s": round(time.perf_counter() - t0, 3), "n_vars": len(var_to_id), "n_clauses": len(clauses), "model": None}

        n_vars = len(var_to_id)
        with tempfile.NamedTemporaryFile("w", suffix=".cnf", dir=str(HERE), delete=False) as fh:
            cnf_path = Path(fh.name)
            fh.write(f"p cnf {n_vars} {len(clauses)}\n")
            for cl in clauses:
                fh.write(" ".join(map(str, cl)) + " 0\n")
        try:
            proc = subprocess.run([str(sbin), str(cnf_path)], capture_output=True, text=True, timeout=timeout_s, check=False)
            rc = proc.returncode
            elapsed = round(time.perf_counter() - t0, 3)
            if rc == 20:
                return {"solver": sname, "status": "unsat", "elapsed_s": elapsed, "n_vars": n_vars, "n_clauses": len(clauses), "model": None}
            if rc == 10:
                assign: dict[int, bool] = {}
                for line in proc.stdout.splitlines():
                    if line.startswith("v "):
                        for tok in line.split()[1:]:
                            iv = int(tok)
                            if iv == 0:
                                break
                            assign[abs(iv)] = (iv > 0)
                model = {}
                for nm, zv in named_vars.items():
                    vid = var_to_id.get(zv.sexpr())
                    model[nm] = assign.get(vid, False) if vid is not None else False
                return {"solver": sname, "status": "sat", "elapsed_s": elapsed, "n_vars": n_vars, "n_clauses": len(clauses), "model": model}
            return {"solver": sname, "status": f"unknown_rc_{rc}", "elapsed_s": elapsed, "n_vars": n_vars, "n_clauses": len(clauses), "model": None}
        except subprocess.TimeoutExpired:
            return {"solver": sname, "status": "timeout", "elapsed_s": round(time.perf_counter() - t0, 3), "n_vars": n_vars, "n_clauses": len(clauses), "model": None}
        finally:
            cnf_path.unlink(missing_ok=True)

    # Pure Z3 fallback
    s = z3.Solver()
    s.set("timeout", timeout_s * 1000)
    s.add(goal)
    st = str(s.check())
    model = None
    if st == "sat":
        m = s.model()
        model = {nm: bool(z3.is_true(m.evaluate(zv, model_completion=True))) for nm, zv in named_vars.items()}
    return {"solver": "z3", "status": st, "elapsed_s": round(time.perf_counter() - t0, 3), "model": model}


def build_strict_reversible_t4(fix_m0_identity: bool = True) -> dict:
    """Strict reversible 1-clean-bit adaptive t=4: c_{j+1} = c_j ^ f_j(r ^ M_{j, c_j}*x)."""
    g = z3.Goal()
    nvars: dict[str, z3.BoolRef] = {}

    def mk(name: str) -> z3.BoolRef:
        v = z3.Bool(name)
        nvars[name] = v
        return v

    # Truth tables f0, f1, f2, f3: F_2^3 -> F_2
    f = [[mk(f"f{j}_{u}") for u in range(8)] for j in range(4)]
    # Symmetry break: flipping f0 and f1 simultaneously swaps c1=0 <-> c1=1 without changing c4
    g.add(z3.Not(f[0][0]))

    # Matrices M0 (fixed I or free) and M_{j, c} for j=1..3, c in {0, 1}
    if fix_m0_identity:
        M0 = [[z3.BoolVal(r == c) for c in range(3)] for r in range(3)]
    else:
        M0 = [[mk(f"M0_{r}_{c}") for c in range(3)] for r in range(3)]
    M = [
        [[[mk(f"M{j}_c{cb}_{r}_{c}") for c in range(3)] for r in range(3)] for cb in range(2)]
        for j in range(1, 4)
    ]

    for r in range(8):
        for x in range(8):
            u0 = xor_const_3(r, apply_mat_bool(M0, x))
            c = mux8(f[0], u0)
            for idx_j in range(3):
                u_c0 = xor_const_3(r, apply_mat_bool(M[idx_j][0], x))
                u_c1 = xor_const_3(r, apply_mat_bool(M[idx_j][1], x))
                val0 = mux8(f[idx_j + 1], u_c0)
                val1 = mux8(f[idx_j + 1], u_c1)
                # Strict reversible XOR toggle: c <- c ^ f_j(r ^ M_{j, c} x)
                c = z3.If(c, z3.Not(val1), val0)
            target = (x == 7)
            g.add(c if target else z3.Not(c))

    res = solve_goal_with_cdcl_or_z3(g, nvars, timeout_s=45)

    # Independent 64/64 reversible execution + exact dirty-register restore verification if SAT!
    verified = 0
    witness = None
    if res["status"] == "sat" and res["model"] is not None:
        m = res["model"]
        ftabs = [[1 if m[f"f{j}_{u}"] else 0 for u in range(8)] for j in range(4)]
        def get_mat(prefix):
            return [[1 if m[f"{prefix}_{r}_{c}"] else 0 for c in range(3)] for r in range(3)]
        m0_val = [[1 if r == c else 0 for c in range(3)] for r in range(3)] if fix_m0_identity else get_mat("M0")
        m_vals = [[get_mat(f"M{j}_c{cb}") for cb in range(2)] for j in range(1, 4)]

        def mat_mul(mat, x):
            out = 0
            for row in range(3):
                acc = 0
                for col in range(3):
                    if mat[row][col] and ((x >> col) & 1):
                        acc ^= 1
                out |= (acc << row)
            return out

        for r in range(8):
            for x in range(8):
                reg_r = r
                # Call 0
                reg_r ^= mat_mul(m0_val, x)
                c = ftabs[0][reg_r]
                reg_r ^= mat_mul(m0_val, x)
                assert reg_r == r
                # Calls 1..3: reversible c <- c ^ f_j(reg_r) -> recover c_old = c ^ f_j(reg_r) -> uncompute reg_r!
                for idx_j in range(3):
                    mask = mat_mul(m_vals[idx_j][c], x)
                    reg_r ^= mask
                    tbit = ftabs[idx_j + 1][reg_r]
                    c_new = c ^ tbit
                    # Recover c_old strictly from (reg_r, c_new) with ZERO extra clean bits!
                    c_old = c_new ^ ftabs[idx_j + 1][reg_r]
                    assert c_old == c
                    # Uncompute dirty register reg_r using recovered c_old!
                    reg_r ^= mat_mul(m_vals[idx_j][c_old], x)
                    assert reg_r == r
                    c = c_new
                if c == (1 if x == 7 else 0) and reg_r == r:
                    verified += 1
        assert verified == 64
        witness = {
            "f_tables": ftabs,
            "M0": m0_val,
            "M_adaptive": {f"M{j}": {"c0": m_vals[j - 1][0], "c1": m_vals[j - 1][1]} for j in range(1, 4)},
        }

    return {
        "fix_m0_identity": fix_m0_identity,
        "solver": res["solver"],
        "status": res["status"],
        "elapsed_s": res["elapsed_s"],
        "n_vars": res.get("n_vars"),
        "n_clauses": res.get("n_clauses"),
        "verified_reversible_64": f"{verified}/64",
        "witness": witness,
    }


def build_oblivious_linear_nonlinear_readout_t4() -> dict:
    """Oblivious linear-in-x M1,M2,M3 (M_{j,0}==M_{j,1}, M0=I), arbitrary nonlinear 1-bit state machine H_j(u, c)."""
    g = z3.Goal()
    nvars: dict[str, z3.BoolRef] = {}

    def mk(name: str) -> z3.BoolRef:
        v = z3.Bool(name)
        nvars[name] = v
        return v

    H0 = [mk(f"H0_{u}") for u in range(8)]
    g.add(z3.Not(H0[0]))  # symmetry break
    H = [[[mk(f"H{j}_{u}_c{cb}") for cb in range(2)] for u in range(8)] for j in range(1, 4)]
    M0 = [[z3.BoolVal(r == c) for c in range(3)] for r in range(3)]
    M = [[[mk(f"Mo{j}_{r}_{c}") for c in range(3)] for r in range(3)] for j in range(1, 4)]

    for r in range(8):
        for x in range(8):
            u0 = xor_const_3(r, apply_mat_bool(M0, x))
            c = mux8(H0, u0)
            for idx_j in range(3):
                uj = xor_const_3(r, apply_mat_bool(M[idx_j], x))
                v0 = mux8([H[idx_j][u][0] for u in range(8)], uj)
                v1 = mux8([H[idx_j][u][1] for u in range(8)], uj)
                c = z3.If(c, v1, v0)
            target = (x == 7)
            g.add(c if target else z3.Not(c))

    res = solve_goal_with_cdcl_or_z3(g, nvars, timeout_s=45)
    verified = 0
    if res["status"] == "sat" and res["model"] is not None:
        m = res["model"]
        h0 = [1 if m[f"H0_{u}"] else 0 for u in range(8)]
        hs = [[[1 if m[f"H{j}_{u}_c{cb}"] else 0 for cb in range(2)] for u in range(8)] for j in range(1, 4)]
        ms = [[[1 if m[f"Mo{j}_{r}_{c}"] else 0 for c in range(3)] for r in range(3)] for j in range(1, 4)]

        def mat_mul(mat, x):
            out = 0
            for row in range(3):
                acc = 0
                for col in range(3):
                    if mat[row][col] and ((x >> col) & 1):
                        acc ^= 1
                out |= (acc << row)
            return out

        for r in range(8):
            for x in range(8):
                c = h0[r ^ x]
                for idx_j in range(3):
                    u = r ^ mat_mul(ms[idx_j], x)
                    c = hs[idx_j][u][c]
                if c == (1 if x == 7 else 0):
                    verified += 1
        assert verified == 64

    return {
        "solver": res["solver"],
        "status": res["status"],
        "elapsed_s": res["elapsed_s"],
        "n_vars": res.get("n_vars"),
        "n_clauses": res.get("n_clauses"),
        "verified_64": f"{verified}/64",
    }


def main() -> int:
    t0 = time.perf_counter()
    r_rev_id = build_strict_reversible_t4(fix_m0_identity=True)
    print(f"[Wall3-t4] strict_rev (M0=I): status={r_rev_id['status']} verified={r_rev_id['verified_reversible_64']} ({r_rev_id['elapsed_s']}s, {r_rev_id['solver']})", flush=True)

    r_rev_free = None
    if r_rev_id["status"] != "sat":
        r_rev_free = build_strict_reversible_t4(fix_m0_identity=False)
        print(f"[Wall3-t4] strict_rev (M0 free): status={r_rev_free['status']} verified={r_rev_free['verified_reversible_64']} ({r_rev_free['elapsed_s']}s, {r_rev_free['solver']})", flush=True)

    r_obliv_nl = build_oblivious_linear_nonlinear_readout_t4()
    print(f"[Wall3-t4] obliv_lin_nl_readout: status={r_obliv_nl['status']} verified={r_obliv_nl['verified_64']} ({r_obliv_nl['elapsed_s']}s, {r_obliv_nl['solver']})", flush=True)

    out = {
        "benchmark": "wall3_t4_exact_reversible_settlement",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "strict_reversible_t4_m0_identity": r_rev_id,
        "strict_reversible_t4_m0_free": r_rev_free,
        "oblivious_linear_nonlinear_readout_t4": r_obliv_nl,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = HERE / "wall3_t4_reversible_settlement.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
