"""Qwen Q4: does the flow saturate or beat a known local-algorithm barrier?

FRAME: calibration

The parity cycle has no overlap gap property, so no OGP lower bound applies to it
and the SoS route died there. Random 3-XORSAT at density alpha > alpha_d does
have OGP, so it is the family where a lower bound actually exists.

This measures the flow on random 3-XORSAT first, at sizes where the cycle was
also measured, so the comparison is like-for-like. If the flow cannot solve
random 3-XORSAT at all, OGP is not the binding constraint and no lower bound is
needed. If it solves it as well as the cycle, then XOR structure was never the
obstacle and the cycle was not special.

alpha = 0.6 easy, 0.9 above the clustering threshold (0.818 for k=3),
1.0 marginal (m = n), 1.2 UNSAT.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/expander_xorsat.py
"""
import json
import random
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

from constraint_relational_trace_v1.constraint_holo import (  # noqa: E402
    ClauseRelation, ConstraintHolo, Literal,
)
from constraint_relational_trace_v1.polynomial_phase_selector_flow import (  # noqa: E402
    integrate_polynomial_phase_selector_flow,
)
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters, clause_constraint_values, projected_euler_step,
    public_perturbed_initial_state, threshold_assignment,
)
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    exact_three_parity_cycle_holo,
)

MAX_SEL = 20_000
MAX_REF = 20_000
H_SEL = 1.0e-3
H_REF = 6.4e-2


def exact3_xorsat(n, alpha, seed):
    """Random 3-XORSAT as exact 3-CNF.

    Each constraint XOR(x,y,z) = b is falsified by exactly 4 of 8 assignments.
    Each falsifying assignment becomes one 3-clause excluding it, so the CNF has
    m constraints and 4m clauses, all of length 3.
    """
    rng = random.Random(seed)
    m = int(round(alpha * n))
    variables = tuple(f"v{i}" for i in range(n))
    clauses = []
    for _ in range(m):
        a, b, c = rng.sample(variables, 3)
        parity = rng.randint(0, 1)
        for bits in range(8):
            x, y, z = (bits >> 2) & 1, (bits >> 1) & 1, bits & 1
            if (x ^ y ^ z) == parity:
                continue  # satisfying, no clause
            # forbid (x, y, z): clause is true unless all three match
            clauses.append(ClauseRelation((
                Literal(a, x == 0),
                Literal(b, y == 0),
                Literal(c, z == 0),
            )))
    return ConstraintHolo.build(variables, tuple(clauses)), m


def gf2_ground_truth(n, alpha, seed):
    """Rank, consistency, and solution count over GF(2).

    Mandatory. `holo.accepts()` can never fire on an unsatisfiable instance, so a
    flow timeout there is a CORRECT result, not a failure. The first version of
    this script did not compute this and reported 7 uninformative rows as
    failures. Never report a flow timeout without it.
    """
    rng = random.Random(seed)
    m = int(round(alpha * n))
    basis = {}
    inconsistent = False
    for _ in range(m):
        a, b, c = rng.sample(range(n), 3)
        parity = rng.randint(0, 1)
        mask = (1 << a) | (1 << b) | (1 << c)
        while mask:
            top = mask.bit_length() - 1
            if top in basis:
                bm, bp = basis[top]
                mask ^= bm
                parity ^= bp
            else:
                basis[top] = (mask, parity)
                break
        if mask == 0 and parity == 1:
            inconsistent = True
    rank = len(basis)
    solutions = 0 if inconsistent else 2 ** (n - rank)
    return {"rank": rank, "sat": not inconsistent, "solutions": solutions}


def run_sel(holo):
    try:
        r = integrate_polynomial_phase_selector_flow(
            holo, step_size=H_SEL, max_steps=MAX_SEL)
        return r.steps_executed, r.converged_to_public_solution
    except Exception as exc:  # noqa: BLE001
        return MAX_SEL, False


def run_ref(holo):
    params = SelfOrganizingFlowParameters()
    st = public_perturbed_initial_state(holo, perturbation=1.0e-2)
    for step in range(MAX_REF + 1):
        cons = clause_constraint_values(holo, st)
        cur = max(cons) if cons else 0.0
        if cur < 0.5 and holo.accepts(threshold_assignment(holo, st)):
            return step, True
        st = projected_euler_step(holo, st, H_REF, params)
    return MAX_REF, False


def main():
    out = {"rows": [], "note": "phase selector h=1e-3, reference h=0.064"}
    print("random 3-XORSAT as exact 3-CNF; reference h=0.064, selector h=1e-3")
    print("A flow timeout on an UNSAT instance is a CORRECT result, not a failure.")
    print(f"{'family':>26} {'vars':>6} {'clauses':>8} {'sol':>4} {'ref':>16} {'selector':>16}")
    for n in (16, 32, 48, 64):
        for alpha in (0.6, 0.9, 1.0):
            truth = gf2_ground_truth(n, alpha, seed=1000 + n)
            holo, m = exact3_xorsat(n, alpha, seed=1000 + n)
            t0 = time.perf_counter()
            rs, rok = run_ref(holo)
            ss, sok = run_sel(holo)
            name = f"3-XORSAT n={n} a={alpha}"
            # A timeout on UNSAT is correct; mark it so it is never read as failure.
            rtag = "OK" if rok else ("n/a" if not truth["sat"] else "FAIL")
            stag = "OK" if sok else ("n/a" if not truth["sat"] else "FAIL")
            print(f"{name:>26} {len(holo.variables):>6} {len(holo.clauses):>8} "
                  f"{'Y' if truth['sat'] else 'N':>4} "
                  f"{rs:>9} {rtag:>6} {ss:>9} {stag:>6}"
                  f"   [{time.perf_counter()-t0:.0f}s]", flush=True)
            out["rows"].append({"family": "3xorsat", "n": n, "alpha": alpha,
                                "vars": len(holo.variables),
                                "clauses": len(holo.clauses),
                                **truth,
                                "ref_steps": rs, "ref_ok": rok,
                                "sel_steps": ss, "sel_ok": sok})
        # matched-size cycle for comparison
        holo = exact_three_parity_cycle_holo(n, 0)
        rs, rok = run_ref(holo)
        ss, sok = run_sel(holo)
        print(f"{'parity cycle n='+str(n):>26} {len(holo.variables):>6} "
              f"{len(holo.clauses):>8} {rs:>9} {'OK' if rok else 'FAIL':>6} "
              f"{ss:>9} {'OK' if sok else 'FAIL':>6}", flush=True)
        out["rows"].append({"family": "cycle", "n": n,
                            "vars": len(holo.variables),
                            "clauses": len(holo.clauses),
                            "ref_steps": rs, "ref_ok": rok,
                            "sel_steps": ss, "sel_ok": sok})
        print()
    Path(__file__).resolve().parent.joinpath("expander_xorsat_results.json").write_text(
        json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
