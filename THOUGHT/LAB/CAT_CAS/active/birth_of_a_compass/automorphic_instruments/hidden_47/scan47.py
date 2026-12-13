"""Apply the two-grid 180-182 search to its adjacent interval, keeping all minima.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B scan47.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from base47 import finish, options, pins
from discover import Operator, STEP, hecke


class Translated(Operator):
    def matrix(self, r):
        # The Chebyshev interpolation and minimization use local coordinates.
        # Every direct collocation, including the grid generating the nodes,
        # uses the physical radius r+4.
        return super().matrix(r+4.)


def compare(a, b, r):
    other = b.refine(r)
    left, first = a.fit(r, True)
    right, second = b.fit(other, True)
    gap = float(np.max(abs(first-second)))
    discrepancy = max(hecke(first), hecke(second))
    row = dict(r=r+4, second_r=other+4, first_residual=left, second_residual=right,
               coefficient_gap=gap, hecke=discrepancy)
    failures = []
    if not (178 <= r < 180 and 178 <= other < 180):
        failures.append("outside")
    if max(left, right) > 1e-6:
        failures.append("residual")
    if abs(r-other) > 1e-6:
        failures.append("radius")
    if gap > 1e-5:
        failures.append("coefficient")
    if discrepancy > 1e-5:
        failures.append("Hecke")
    return row, failures, first.tolist(), second.tolist()


def scan(workers, write):
    src = pins("scan47.py", "../hidden_37/discover.py", "../spectral_160_170/panel160.py",
               "../spectral_60_70/accurate_wave.py", "../hardening/collocation.py")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        a = Translated((.59, .67), 64, 160, 1.531, 1344, pool)
        mesh = 178+np.arange(-4, 805)*STEP
        values = [a.fit(r)[0] for r in mesh]
        starts = [a.refine(float(mesh[j])) for j in range(1, len(mesh)-1)
                  if values[j] <= min(values[j-1], values[j+1])]
        print("Local minima", len(starts), flush=True)
        b = Translated((.61, .69), 63, 182, 1.52, 1472, pool)
        accepted, rejected = [], []
        for row, faults, first, second in pool.map(lambda r: compare(a, b, r), sorted(starts)):
            if accepted and abs(accepted[-1]["r"]-row["r"]) <= 1e-7:
                faults.append("duplicate")
            if faults:
                rejected.append(dict(**row, reasons=faults))
            else:
                accepted.append(dict(**row, index=1+len(accepted), first=first, second=second))
    print("Accepted", len(accepted), "rejected", len(rejected))
    for key in ("first_residual", "second_residual", "coefficient_gap", "hecke"):
        print(key, max((item[key] for item in accepted), default=None))
    finish("candidates.json", src, write, local_minima=len(starts), forms=accepted, rejected=rejected,
           start=182., end=184., step=STEP)


if __name__ == "__main__":
    args = options(__doc__)
    scan(args.workers, args.write)
