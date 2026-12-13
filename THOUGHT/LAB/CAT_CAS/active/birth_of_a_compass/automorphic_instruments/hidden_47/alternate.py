"""Post-score sensitivity check at the existing fitted radii with a new quadrature.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B alternate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from math import log, pi

import numpy as np
from scipy.linalg import lstsq

from base47 import P, check, finish, options, pins, require
from prime_observer import dirichlet_coefficients


def alternative(packet, r):
    # Separate Hecke recurrence, independent unit perturbations of three weights.
    def series(abc):
        return dirichlet_coefficients((*P, 41, 43, 47), np.r_[packet, abc], limit=96)
    base = series(np.zeros(3))
    coeff = np.column_stack([base, *(series(delta)-base for delta in np.eye(3))])
    u = log(2*pi*41/r)+np.linspace(-.10, .06, 17)
    n = np.arange(1, 97)
    theta = 1.52
    t = np.linspace(0., 7., 7*240+1)
    bend = np.cosh(t)*np.cos(theta)+1j*np.sinh(t)*np.sin(theta)
    def radial(y):
        argument = 2*pi*y*n
        integrand = np.exp(1j*r*t-argument[:, None]*bend)
        k = np.trapezoid(integrand.real, x=t, axis=1)
        return y**1.5*((n*k)@coeff)
    mat = np.array([radial(np.exp(v))+radial(np.exp(-v)) for v in u])
    # QR with column pivoting instead of the registered SVD least squares.
    beta, _, rank, _ = lstsq(mat[:, 1:], -mat[:, 0], lapack_driver="gelsy")
    require(rank == 3, "Deficient responses")
    return beta


def run(write):
    src = pins("alternate.py", "results.json", "fits.json", "prefixes.json", "candidates.json",
               "labels.json", "../prime_observer.py")
    result = check("results.json")
    forms = check("candidates.json")["forms"]
    labels = check("labels.json")["forms"]
    order = {tuple(t["first"][p-1] for p in P): t for t in forms}
    records = []
    for packet, row in zip(check("prefixes.json")["packets"], check("fits.json")["rows"], strict=True):
        p = np.asarray(packet, float)
        candidate = [t for values, t in order.items() if max(abs(p-values)) <= .500001e-6]
        require(len(candidate) == 1, "Ambiguous key")
        c = candidate[0]
        i = c["index"]
        (q,) = [v["second"]["value"] for v in labels if v["index"] == i]
        target = np.array([c["second"][40], c["second"][42], q])
        alt = alternative(p, row["r"])
        frozen = np.asarray(row["raw"]["three"])
        flips = np.flatnonzero((abs(frozen-target) <= .01) != (abs(alt-target) <= .01))
        records.append(dict(index=i, change=abs(alt-frozen).tolist(), flips=flips.tolist(),
                            alt=alt.tolist(), target=target.tolist()))
    require(len(set(v["index"] for v in records)) == len(forms) == result["n"], "Coverage")
    peak = np.max([v["change"] for v in records], axis=0).tolist()
    changed = [v["index"] for v in records if v["flips"]]
    print("Peak changes", peak, "changed decisions", changed)
    finish("alternate.json", src, write, rows=records, maximum=peak, changed=changed)


if __name__ == "__main__":
    run(options(__doc__).write)
