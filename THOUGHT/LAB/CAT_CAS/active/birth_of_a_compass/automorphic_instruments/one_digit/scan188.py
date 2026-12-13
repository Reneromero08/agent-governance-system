"""Discover the fresh two-grid panel and release only rounded inputs and wave seeds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B scan188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from math import pi

import numpy as np
from scipy.fft import dct

from digitbase import P, finish, micro, options, pins, require
from discover import Operator, HALF, N, STEP, hecke
from band170 import BoundedContour
from collocation import Geometry

SCAN = ("scan188.py", "../hidden_37/discover.py", "../spectral_160_170/panel160.py",
        "../spectral_60_70/accurate_wave.py", "../hardening/collocation.py")


class Grid(Operator):
    """Keep the interpolator's coordinates and evaluate at physical r = local + 10."""
    def __init__(self, heights, modes, count, theta, density, pool):
        self.geometry = Geometry.sample(heights, modes, count)
        t = np.arange(density*7+1)/density
        weights = np.ones_like(t)/density
        weights[[0, -1]] *= .5
        self.contour = BoundedContour(theta, t, np.cosh(t), np.sinh(t), weights)
        nodes = 179+HALF*np.cos(pi*(np.arange(N)+.5)/N)
        values = np.stack(list(pool.map(self.matrix, nodes)))
        self.poly = dct(values, type=2, axis=0)/N
        self.poly[0] *= .5

    def matrix(self, r):
        return super().matrix(r+10.)

    def exact(self, r):
        a = self.matrix(r)
        norms = np.linalg.norm(a[:, 1:], axis=0)
        b, _, rank, _ = np.linalg.lstsq(a[:, 1:]/norms, -a[:, 0], rcond=1e-13)
        require(rank == len(norms), "Collocation rank")
        x = np.r_[1., b/norms]
        return a@x/np.linalg.norm(a[:, 0]), x[:47]

    def improve(self, r):
        err, _ = self.exact(r)
        delta = (self.exact(r+1e-7)[0]-err)/1e-7
        z = float(r-(err@delta)/(delta@delta))
        residual, x = self.exact(z)
        require(np.isfinite(x).all() and np.isfinite(residual).all(), "Finite reference")
        return z+10, float(np.linalg.norm(residual)), x


def compare(a, b, local):
    r, e1, x = a.improve(local)
    s, e2, y = b.improve(b.refine(local))
    gap = float(max(abs(x-y)))
    h = max(hecke(x), hecke(y))
    row = dict(start=local+10, r=r, second_r=s, first_residual=e1, second_residual=e2,
               coefficient_gap=gap, hecke=h)
    bad = [name for name, reject in [
        ("outside", not (188 <= r < 190 and 188 <= s < 190)),
        ("residual", max(e1, e2) > 1e-6), ("radius", abs(s-r) > 1e-6),
        ("coefficient", gap > 1e-5), ("Hecke", h > 1e-5)] if reject]
    return row, bad, x.tolist(), y.tolist()


def scan(args):
    src = pins(*SCAN)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        a = Grid((.63, .70), 66, 156, 1.532, 224, pool)
        mesh = 178+np.arange(-4, 805)*STEP
        values = [a.fit(r)[0] for r in mesh]
        starts = sorted(a.refine(float(mesh[j])) for j in range(1, len(mesh)-1)
                        if values[j] <= min(values[j-1], values[j+1]))
        print("Minima", len(starts), flush=True)
        b = Grid((.65, .72), 65, 172, 1.537, 248, pool)
        jobs = starts if args.write else reversed(starts)
        checks = list(pool.map(lambda u: compare(a, b, u), jobs))
    forms, rejected = [], []
    for row, bad, one, two in (checks if args.write else checks[::-1]):
        if forms and abs(forms[-1]["r"]-row["r"]) <= 1e-7:
            bad.append("duplicate")
        if bad:
            rejected.append(dict(**row, reasons=bad))
        else:
            forms.append(dict(**row, index=len(forms)+1, first=one, second=two))
    print("Accepted", len(forms), "rejections", [r["reasons"] for r in rejected])
    require(len(forms)+len(rejected) == len(starts), "Incomplete enumeration")
    finish("catalogue.json", src, args.write, minima=len(starts), forms=forms, rejected=rejected)
    require(len(forms) >= 10, "Too few candidates")
    print("Worst grid gap", max(f["coefficient_gap"] for f in forms))
    src = pins(*SCAN, "catalogue.json")
    indexes = np.random.default_rng(538151).permutation(len(forms))
    packets = [[micro(forms[j]["first"][p-1]) for p in P] for j in indexes]
    require(len(set(map(tuple, packets))) == len(forms), "Repeated input")
    finish("public.json", src, args.write, primes=P, packets=packets)
    finish("seeds.json", src, args.write, forms=[
        dict(index=f["index"], r=format(f["r"], ".6f")) for f in forms])


if __name__ == "__main__":
    scan(options(__doc__))
