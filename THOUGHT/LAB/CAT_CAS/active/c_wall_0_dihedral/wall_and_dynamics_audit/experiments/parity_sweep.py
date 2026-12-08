"""Qwen A: reconcile the parity contradiction. Sweep n on both flows, same

FRAME: calibration
initial-state rule, same step size, report steps-to-solution.

Cells: exact_three_parity_cycle_holo(n, 0) -> 3n variables.
Both flows, identical h and perturbation, so the only variable is the dynamics.
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]

sys.path.insert(
    0,
    str(REPO) + "/"
    "THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/"
    "14_noncollapse_frontier",
)

from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters,
    clause_constraint_values,
    projected_euler_step,
    public_perturbed_initial_state,
    threshold_assignment,
)
from constraint_relational_trace_v1.polynomial_phase_selector_flow import (  # noqa: E402
    PhaseSelectorParameters,
    integrate_phase_selector_until_solution,
)
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    exact_three_parity_cycle_holo,
)

H = 0.064
MAX_STEPS = 120_000
PERT = 0.01


def ref_run(holo, max_steps=MAX_STEPS):
    params = SelfOrganizingFlowParameters()
    state = public_perturbed_initial_state(holo, perturbation=PERT)
    last = 0.0
    for step in range(max_steps + 1):
        cons = clause_constraint_values(holo, state)
        assign = threshold_assignment(holo, state)
        last = max(cons) if cons else 0.0
        if last < 0.5 and holo.accepts(assign):
            return step, True, last
        state = projected_euler_step(holo, state, H, params)
    return max_steps, False, last


def sel_run(holo, max_steps=MAX_STEPS):
    try:
        res = integrate_phase_selector_until_solution(
            holo, [], [], PhaseSelectorParameters(), h=H, max_steps=max_steps
        )
    except TypeError:
        res = integrate_phase_selector_until_solution(
            holo, PhaseSelectorParameters(), h=H, max_steps=max_steps
        )
    steps = getattr(res, "steps", None)
    ok = getattr(res, "solved", None)
    viol = getattr(res, "final_violation", None)
    if steps is None:
        return res
    return steps, ok, viol


def main():
    print(f"h={H}  pert={PERT}  max_steps={MAX_STEPS}", flush=True)
    print(f"{'n':>5} {'vars':>6} {'clauses':>8} {'ref':>22} {'selector':>22}", flush=True)
    sizes = [4, 8, 12, 16, 24, 32, 40, 48, 64, 96, 128]
    for n in sizes:
        holo = exact_three_parity_cycle_holo(n, 0)
        t0 = time.perf_counter()
        try:
            rs, rok, rv = ref_run(holo)
            ref = f"{rs:>7} {'OK' if rok else 'FAIL':>4} {rv:>6.3f}"
        except Exception as exc:  # noqa: BLE001
            ref = f"{type(exc).__name__}: {exc}"[:22]
        try:
            out = sel_run(holo)
            if isinstance(out, tuple) and len(out) == 3:
                ss, sok, sv = out
                sel = f"{ss:>7} {'OK' if sok else 'FAIL'} {float(sv):>6.3f}"
            else:
                sel = str(out)[:22]
        except Exception as exc:  # noqa: BLE001
            sel = f"{type(exc).__name__}: {exc}"[:22]
        print(
            f"{n:>5} {len(holo.variables):>6} {len(holo.clauses):>8} "
            f"{ref:>22} {sel:>22}   [{time.perf_counter()-t0:.0f}s]",
            flush=True,
        )


if __name__ == "__main__":
    main()
