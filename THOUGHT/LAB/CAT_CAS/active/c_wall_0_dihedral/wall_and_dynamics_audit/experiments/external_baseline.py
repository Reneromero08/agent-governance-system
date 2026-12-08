"""Qwen C4/C5: external zero point. Run commodity CDCL on the exact CNFs the

FRAME: calibration
flows wall on. Converts "wall at ~190 variables" into units of significance.

Families:
  exact_three_parity_cycle_holo(n, 0)   XOR cycle, 3n vars (Qwen Q5)
  v19 factor_cnf(N)                     factoring multiplier

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/external_baseline.py
"""
import sys
import time
from pathlib import Path

# --- CAT_CAS post-refactor path resolver (Pass 2) ---
def _cat_cas_paths():
    for _p in Path(__file__).resolve().parents:
        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():
            if str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            break
    from _lib.paths import cat_cas_root as _cc_root, repo_root as _repo_root, resolve_path as _resolve_path
    return _cc_root, _repo_root, _resolve_path
_cc_root, _repo_root, _resolve_path = _cat_cas_paths()


HERE = Path(__file__).resolve().parent
REPO = _repo_root()

sys.path.insert(
    0,
    str(REPO) + "/"
    "THOUGHT/LAB/CAT_CAS/baselines/b08_phase_bm_reference/phase6_construct_terminus/"
    "14_noncollapse_frontier",
)
sys.path.insert(
    0,
    str(REPO) + "/"
    "THOUGHT/LAB/CAT_CAS/2_substrate_expansion/07_quantum_simulator",
)

from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    exact_three_parity_cycle_holo,
)
from pysat.solvers import Solver  # noqa: E402


def dimacs(holo):
    index = {v: i + 1 for i, v in enumerate(holo.variables)}
    clauses = []
    for clause in holo.clauses:
        lits = []
        for lit in clause.literals:
            i = index[lit.variable]
            lits.append(i if lit.positive else -i)
        clauses.append(lits)
    return len(holo.variables), clauses


def bench(varname, nvars, clauses, solvers=("kissat404", "cadical195", "glucose42")):
    row = [f"{varname:>20}", f"{nvars:>6}", f"{len(clauses):>7}"]
    for name in solvers:
        try:
            t0 = time.perf_counter()
            with Solver(name=name, bootstrap_with=clauses) as s:
                sat = s.solve()
            dt = time.perf_counter() - t0
            row.append(f"{name}:{'S' if sat else 'U'} {dt*1000:>8.2f}ms")
        except Exception as exc:  # noqa: BLE001
            row.append(f"{name}:ERR {type(exc).__name__}")
    return "  ".join(row)


def main():
    print("=== parity XOR cycle (3n vars) ===", flush=True)
    print(f"{'instance':>20} {'vars':>6} {'clauses':>7}  solvers", flush=True)
    for n in (8, 16, 32, 64, 128, 256, 512, 1024):
        holo = exact_three_parity_cycle_holo(n, 0)
        nv, cl = dimacs(holo)
        print(bench(f"parity n={n}", nv, cl), flush=True)

    print(flush=True)
    print("=== parity XOR cycle, ODD charge (UNSAT control) ===", flush=True)
    for n in (8, 16, 64, 256):
        holo = exact_three_parity_cycle_holo(n, 1)
        nv, cl = dimacs(holo)
        print(bench(f"parity n={n} charge=1", nv, cl), flush=True)

    print(flush=True)
    print("=== factoring multiplier ===", flush=True)
    import importlib.util as iu

    spec = iu.spec_from_file_location(
        "v19",
        str(REPO) + "/"
        "THOUGHT/LAB/CAT_CAS/2_substrate_expansion/07_quantum_simulator/"
        "v19_factoring_sat/exp_v19_factoring_sat.py",
    )
    v19 = iu.module_from_spec(spec)
    spec.loader.exec_module(v19)
    for N in (15, 21, 35, 55, 77, 143):
        cnf, holo, pv, qv = v19.factor_cnf(N)
        nv, cl = dimacs(holo)
        print(bench(f"factor N={N}", nv, cl), flush=True)


if __name__ == "__main__":
    main()
