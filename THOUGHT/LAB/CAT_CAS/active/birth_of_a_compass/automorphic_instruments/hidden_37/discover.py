"""Find new odd numerical states using modular collocation only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B discover.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor
from math import gcd

import numpy as np
from numpy.polynomial.chebyshev import chebval
from scipy.fft import dct
from scipy.optimize import minimize_scalar

from base37 import finish, options, pins, require
from band170 import BoundedContour
from collocation import Geometry

HALF = 1.025
STEP = 1/400
N = 28


class Operator:
    """Interpolate in r to scan densely. Re-evaluate candidates directly."""

    def __init__(self, heights, modes, count, theta, nodes, workers):
        self.geometry = Geometry.sample(heights, modes, count)
        self.contour = BoundedContour.build(theta, nodes)
        sample = 179+HALF*np.cos(np.pi*(np.arange(N)+.5)/N)
        table = np.stack(list(workers.map(self.matrix, sample)))
        self.poly = dct(table, type=2, axis=0)/(N*1.)
        self.poly[0] *= .5

    def matrix(self, r):
        g = self.geometry
        return (g.raw_sine*self.contour.scaled_k(g.raw_y, r)
                -g.reduced_sine*self.contour.scaled_k(g.reduced_y, r))

    def fit(self, r, exact=False):
        a = self.matrix(r) if exact else chebval((r-179)/HALF, self.poly)
        norms = np.linalg.norm(a[:, 1:], axis=0)
        b, _, rank, _ = np.linalg.lstsq(a[:, 1:]/norms, -a[:, 0], rcond=1e-13)
        require(rank == len(norms), "Collocation rank")
        coeff = np.r_[1., b/norms]
        defect = np.linalg.norm(a@coeff)/np.linalg.norm(a[:, 0])
        return float(defect), coeff[:45]

    def refine(self, center):
        result = minimize_scalar(lambda delta: self.fit(center+delta)[0],
                                 method="bounded", bounds=(-STEP, STEP),
                                 options={"xatol": 1e-13})
        require(result.success, "Refinement failed")
        return float(center+result.x)


def hecke(a):
    return float(max(abs(a[m-1]*a[n-1]-sum(
        a[m*n//(d*d)-1] for d in range(1, gcd(m, n)+1) if gcd(m, n) % d == 0))
        for m in range(2, 7) for n in range(m, 45//m+1)))


def prepare(workers, write):
    sources = pins("discover.py", "../spectral_160_170/panel160.py",
                   "../spectral_60_70/accurate_wave.py", "../hardening/collocation.py")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        left = Operator((.59, .67), 64, 160, 1.531, 1344, pool)
        mesh = 178+np.arange(-4, 805)*STEP
        scores = [left.fit(q)[0] for q in mesh]
        minima = [float(mesh[j]) for j in range(1, len(mesh)-1)
                  if scores[j] <= min(scores[j-1], scores[j+1])]
        starts = [left.refine(q) for q in minima]
        print(len(starts), "local minima on first grid", flush=True)
        right = Operator((.61, .69), 63, 182, 1.52, 1472, pool)

        def compare(r):
            other = right.refine(r)
            e1, one = left.fit(r, True)
            e2, two = right.fit(other, True)
            dc = float(np.max(abs(one-two)))
            h = max(hecke(one), hecke(two))
            diag = dict(r=r, second_r=other, first_residual=e1, second_residual=e2,
                        coefficient_gap=dc, hecke=h)
            reasons = []
            if not (178 <= r < 180 and 178 <= other < 180):
                reasons.append("outside")
            if max(e1, e2) > 1e-6:
                reasons.append("residual")
            if abs(other-r) > 1e-6:
                reasons.append("radius")
            if dc > 1e-5:
                reasons.append("coefficient")
            if h > 1e-5:
                reasons.append("Hecke")
            return diag, reasons, one.tolist(), two.tolist()

        accepted, rejected = [], []
        for diag, reasons, one, two in pool.map(compare, sorted(starts)):
            if accepted and abs(accepted[-1]["r"]-diag["r"]) <= 1e-7:
                reasons.append("duplicate")
            if reasons:
                rejected.append(dict(**diag, reasons=reasons))
            else:
                accepted.append(dict(**diag, index=1+len(accepted), first=one, second=two))

    print("Accepted", len(accepted), "rejected", len(rejected), flush=True)
    for key in ("first_residual", "second_residual", "coefficient_gap", "hecke"):
        print("maximum", key, max((z[key] for z in accepted), default=None))
    finish("candidates.json", sources, write, forms=accepted, rejected=rejected,
           start=178., end=180., step=STEP, local_minima=len(starts))


if __name__ == "__main__":
    args = options(__doc__)
    prepare(args.workers, args.write)
