"""Use optimization only for proposals, then verify the proposed cones by balls.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: known support columns in the admitted measurement coordinates.
VERIFICATION INPUTS: none. Additional probes are held by the caller.
"""
import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from flint import arb_mat
from design import R, check


def propose(cost, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*", category=OptimizeWarning)
        return linprog(cost, method="highs-ds", options={"threads": 1, "parallel": False,
                       "primal_feasibility_tolerance": 1e-9}, **kwargs)


def fit(cols, rhs, rewards):
    matrix = np.array(cols, dtype=float).T
    target = np.asarray(rhs, dtype=float)
    result = propose(-np.array(rewards, dtype=float), A_eq=matrix, b_eq=target)
    if not result.success:
        # To prove impossibility, find a real functional nonnegative on the
        # generators, strictly negative at the desired point.
        dual = propose(target, A_ub=-matrix.T, b_ub=np.zeros(len(cols)), bounds=(-1, 1))
        if dual.success:
            v = [int(round(2**36*u)) for u in dual.x]
            if all(x[0] == 1 for x in cols):
                # Offset the affine comparison at cost of a tiny constant.
                v[0] += 1024
            if min(sum(a*b for a, b in zip(v, c)) for c in cols) >= 0 and sum(
                    a*b for a, b in zip(v, rhs)) < 0:
                return None, dict(verdict="excluded", witness=v)
        return None, dict(verdict="inconclusive", status=int(result.status))
    ids = np.flatnonzero(result.x > 1.e-11).tolist()
    if len(ids) != len(rhs):
        return None, dict(verdict="degenerate proposal", basis=ids)
    base = arb_mat([[cols[i][k] for i in ids] for k in range(len(rhs))])
    check(0 not in base.det(), "indeterminate determinant")
    x = base.solve(arb_mat([[s] for s in rhs]))
    weights = [R(0) for _ in cols]
    for j, i in enumerate(ids):
        weights[i] = x[j, 0]
        check(weights[i] > 0, "not a positive witness")
    for j, wanted in enumerate(rhs):
        gap = sum(w*c[j] for w, c in zip(weights, cols))-wanted
        check(0 in gap and abs(gap) < R("1e-17"), "consistency")
    return weights, dict(verdict="certified", basis=ids,
                         amplitudes=[float(weights[i]) for i in ids],
                         width=max(float(weights[i].rad()) for i in ids))
