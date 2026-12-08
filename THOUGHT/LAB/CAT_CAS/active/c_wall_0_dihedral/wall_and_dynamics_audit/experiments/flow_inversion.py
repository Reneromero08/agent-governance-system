"""Inversion test: reference flow vs phase selector, on both families.

FRAME: calibration

Two different dynamics have been conflated:

  1  self_organizing_clause_flow  (voltages + memory)      used in the parity runs
  2  polynomial_phase_selector_flow (cos/sin + selectors)   used in V19/V21 factoring

Parity result came from (1). Factoring result came from (2). The claim
"multiplier fails at 80 vars while parity solves at 2304" compares them
across algorithms and is therefore invalid.

This runs both flows on both families to find out which flow is good at what.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/flow_inversion.py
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

BASE = (str(REPO) + "/"
        "THOUGHT/LAB/CAT_CAS/baselines/b08_phase_bm_reference/phase6_construct_terminus/"
        "14_noncollapse_frontier")
sys.path.insert(0, BASE)
sys.path.insert(0, str(_cc_root() / "2_substrate_expansion/07_quantum_simulator/v19_factoring_sat"))
sys.path.insert(0, BASE + "/../../../../2_substrate_expansion/07_quantum_simulator/v21_multifoliation")

from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters as RefParams,
    integrate_reference_until_solution,
)
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    clause_constraint_values,
    projected_euler_step,
    threshold_assignment,
)
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    public_perturbed_initial_state,
)
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    exact_three_parity_cycle_holo,
)
import exp_v19_factoring_sat as v19  # noqa: E402
import exp_v21_multifoliation as v21  # noqa: E402
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters as SelParams,
)

MAX_REF = 50_000
MAX_SEL = 50_000
H_REF = 2.0e-3
H_SEL = 0.005


def ref_run(holo):
    st = public_perturbed_initial_state(holo, perturbation=0.01)
    best = float("inf")
    params = RefParams()
    for step in range(MAX_REF + 1):
        cons = clause_constraint_values(holo, st)
        cur = max(cons) if cons else 0.0
        best = min(best, cur)
        a = threshold_assignment(holo, st)
        if cur < 0.5 and holo.accepts(a):
            return step, True, best
        if step == MAX_REF:
            break
        st = projected_euler_step(holo, st, H_REF, params)
    return MAX_REF, False, best


def sel_run(holo):
    try:
        r = v21.run_foliation(
            holo, [], [], SelParams(alpha=10.0, beta=20.0, gamma=0.49,
                                    delta=0.1, zeta=0.2,
                                    long_memory_cap_factor=1.0e4),
            H_SEL, 40.0, 20.0, 4.0, "exact_product", 0.01,
            max_steps=MAX_SEL,
        )
        return r["steps"], bool(r["converged"]), None
    except Exception as exc:  # noqa: BLE001
        return -1, False, f"{type(exc).__name__}: {exc}"


def main():
    print(f"{'family':>22} {'vars':>6} {'clauses':>8} {'ref':>18} {'selector':>18}",
          flush=True)
    cases = []
    for N in (15, 21):
        cnf, holo, pv, qv = v19.factor_cnf(N)
        cases.append((f"multiplier N={N}", holo, H_REF, H_SEL))
    for n in (8, 16, 32):
        cases.append((f"parity exact3 n={n}", exact_three_parity_cycle_holo(n, 0), H_REF, H_SEL))

    for name, holo, h_ref, h_sel in cases:
        t0 = time.perf_counter()
        rs, rok, rbest = ref_run(holo)
        t1 = time.perf_counter()
        ss, sok, serr = sel_run(holo)
        t2 = time.perf_counter()
        rb = f"{rbest:.3f}" if isinstance(rbest, float) else str(rbest)
        print(f"{name:>22} {len(holo.variables):>6} {len(holo.clauses):>8} "
              f"{rs:>7} {str(rok):>5} {rb:>5} | "
              f"{ss:>7} {str(sok):>5}  ({t1-t0:.0f}s/{t2-t1:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
