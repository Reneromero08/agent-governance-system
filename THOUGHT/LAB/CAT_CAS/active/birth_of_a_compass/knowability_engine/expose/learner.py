"""Discover separating measurements from arbitrary commuting actions.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: matrices, scalar costs, carried rule and tolerance.
VERIFICATION INPUTS: none. No labels, field, signals or action types.
"""
from itertools import combinations
import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning


def joint(actions):
    """Simultaneously diagonalize, with a deterministic generic pencil."""
    arr = np.asarray(actions, dtype=float)
    scales = np.max(np.abs(arr), axis=(1, 2))
    rng = np.random.default_rng(8801)
    test = np.einsum("j,jab->ab", rng.standard_normal(len(arr))/scales, arr)
    eig, v = np.linalg.eig(test)
    if np.max(np.abs(eig.imag)) > 1.e-8 or np.min(np.diff(np.sort(eig.real))) < 1.e-8:
        raise ValueError("unresolved pencil")
    v = v[:, eig.real.argsort()].real
    lam = np.einsum("ai,jai->ij", v, arr @ v)
    if np.max(np.abs(arr @ v - v * lam.T[:, None, :])) > 1.e-7:
        raise ValueError("inconsistent actions")
    return lam


def identifies(x):
    return all(abs(a-b).max() > 1.e-7 for a, b in combinations(x, 2))


def lp(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        result = linprog(*args, method="highs", options={"threads": 1}, **kwargs)
    if result.status not in (0, 2):
        raise ArithmeticError(result.message)
    return result


def alias(lam, chosen, metrics):
    """Seek a sparse rival and freeze every coordinate it fools."""
    x = lam[:, chosen]
    n = len(x)
    for i, j in combinations(range(n), 2):
        if abs(x[i]-x[j]).max() < 1.e-7:
            same = np.flatnonzero(abs(lam[i]-lam[j]) < 1.e-7)
            return dict(chosen=chosen, row=i, support=[j], minor=[], same=same.tolist())
    for i in range(n):
        others = [k for k in range(n) if k != i]
        metrics["alias_lp"] += 1
        rhs = np.r_[1., x[i]]
        eq = np.vstack([np.ones(n-1), x[others].T])
        sol = lp(np.arange(n-1, dtype=float), A_eq=eq, b_eq=rhs)
        if sol.status == 2:
            continue
        w = sol.x
        support = [others[k] for k in np.flatnonzero(w > 1.e-8)]
        if len(support) < 2:
            raise ValueError("unsupported alias")
        same = np.flatnonzero(abs(w @ lam[others] - lam[i]) < 1.e-7)
        rows = lam[support]
        # Send a nonsingular subsystem. The checker reconstructs all weights.
        minor = next(cols for cols in combinations(chosen, len(support)-1)
                     if abs(np.linalg.det(np.column_stack([np.ones(len(rows)),
                                                          rows[:, cols]]))) > 1.e-8)
        return dict(chosen=chosen, row=i, support=support, minor=list(minor),
                    same=same.tolist())
    return None


def normal(v):
    den = np.max(abs(v))
    if den == 0:
        raise ValueError("no direction")
    return np.rint(1.e7 * v/den).astype(int).tolist()


def normals(x, metrics):
    """A strictly exposing linear functional for each pure mode."""
    ans = []
    for i in range(len(x)):
        m = x.shape[1]
        metrics["directions_lp"] += 1
        res = lp(np.zeros(m), A_ub=np.delete(x, i, axis=0)-x[i],
                 b_ub=-np.ones(len(x)-1), bounds=(None, None))
        if not res.success:
            raise ValueError("unexposed")
        ans.append(normal(res.x))
    return ans


def mine(x, degrees):
    """Retain a power when its graph is affine in a different operation."""
    m = x.shape[1]
    for degree in degrees:
        hits = []
        for i in range(m):
            if len(set(np.round(x[:, i], 7))) < degree+1:
                continue
            for j in range(m):
                if i == j:
                    continue
                M = np.column_stack([np.ones(len(x)), x[:, i], x[:, j]])
                coef, _, rank, _ = np.linalg.lstsq(M, x[:, i]**degree, rcond=None)
                small = np.rint(coef*1000000)/1000000
                if rank == 3 and abs(M @ small - x[:, i]**degree).max() < 1.e-7:
                    hits.append([i, j, *small.tolist()])
        if hits:
            return degree, hits
    return None, []


def reuse(x, retained):
    if retained != 2:
        return None
    degree, hits = mine(x, [retained])
    if degree is None:
        return None
    sources = sorted({hit[0] for hit in hits})
    if not identifies(x[:, sources]):
        return None
    dirs = []
    for row in x:
        v = np.zeros(len(row))
        for idx in sources:
            i, j, _, slope, other = next(t for t in hits if t[0] == idx)
            v[i] += 2*row[i]-slope
            v[j] -= other
        dirs.append(normal(v))
    return dirs


def search(lam, costs, retained=None):
    pool = [tuple(ids) for k in range(1, len(costs)+1)
            for ids in sorted(combinations(range(len(costs)), k),
                              key=lambda ids: (sum(costs[i] for i in ids), ids))]
    naive = next(ids for ids in pool if identifies(lam[:, ids]))
    stats = dict(alias_lp=0, directions_lp=0, skipped=0)
    fails = []
    for ids in pool:
        if any(set(ids).issubset(r["same"]) for r in fails):
            stats["skipped"] += 1
            continue
        x = lam[:, ids]
        via = reuse(x, retained)
        if via is None:
            witness = alias(lam, ids, stats)
            if witness is not None:
                fails.append(witness)
                continue
        directions = via if via is not None else normals(x, stats)
        degree, laws = mine(x, [2, 3, 4])
        return dict(selected=ids, identify=naive, cuts=fails, directions=directions,
                    via_memory=via is not None, degree=degree, laws=laws,
                    work=stats)
    raise ArithmeticError("no safe intervention")


def read(centers, packet, radius):
    """Input and center words have 48 fractional bits, in response units."""
    return [i for i, row in enumerate(centers)
            if max(abs(a-b) for a, b in zip(row, packet, strict=True)) <= radius]
