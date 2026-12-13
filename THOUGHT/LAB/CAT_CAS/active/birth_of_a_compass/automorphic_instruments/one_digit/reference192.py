"""Translate the 188 scan by four and apply the same two independent reference methods.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reference192.py scan --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from unittest.mock import patch

from digitbase import micro
from band192 import CEILING, P, check, finish, options, pins, require
from scan188 import Grid, Operator, STEP, SCAN, hecke
import compare190


LOW = CEILING-2
OFFSET = LOW-178


class Shifted(Grid):
    def matrix(self, r):
        return Operator.matrix(self, r+OFFSET)

    def improve(self, r):
        # Grid.improve returns the local solution plus ten.
        t, err, coeff = super().improve(r)
        return t+(OFFSET-10), err, coeff


def compare(a, b, local):
    r, e1, x = a.improve(local)
    s, e2, y = b.improve(b.refine(local))
    gap = float(max(abs(x-y)))
    h = max(hecke(x), hecke(y))
    row = dict(start=local+OFFSET, r=r, second_r=s, first_residual=e1, second_residual=e2,
               coefficient_gap=gap, hecke=h)
    bad = [name for name, reject in [
        ("outside", not (LOW <= r < CEILING and LOW <= s < CEILING)),
        ("residual", max(e1, e2) > 1e-6), ("radius", abs(s-r) > 1e-6),
        ("coefficient", gap > 1e-5), ("Hecke", h > 1e-5)] if reject]
    return row, bad, x.tolist(), y.tolist()


def scan(args):
    src = pins("reference192.py", *SCAN)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        a = Shifted((.63, .70), 66, 156, 1.532, 224, pool)
        mesh = 178+np.arange(-4, 805)*STEP
        values = [a.fit(r)[0] for r in mesh]
        starts = sorted(a.refine(float(mesh[j])) for j in range(1, len(mesh)-1)
                        if values[j] <= min(values[j-1], values[j+1]))
        print("Minima", len(starts), flush=True)
        b = Shifted((.65, .72), 65, 172, 1.537, 248, pool)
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
    src = pins("reference192.py", *SCAN, "catalogue.json")
    indexes = np.random.default_rng(538171).permutation(len(forms))
    packets = [[micro(forms[j]["first"][p-1]) for p in P] for j in indexes]
    require(len(set(map(tuple, packets))) == len(forms), "Repeated input")
    finish("public.json", src, args.write, primes=P, packets=packets)
    finish("seeds.json", src, args.write, forms=[
        dict(index=f["index"], r=format(f["r"], ".6f")) for f in forms])


if __name__ == "__main__":
    args = options(__doc__, ("scan", "wave", "direct"))
    if args.stage == "scan":
        scan(args)
    else:
        # Keep the reference algorithms identical. Route just the records and
        # their source hashes to this panel. Neither reference reads forecasts.
        with patch.multiple(compare190, pins=pins, check=check, finish=finish,
                            LINKS=("reference192.py", *compare190.LINKS)), \
                ThreadPoolExecutor(max_workers=args.workers) as pool:
            if args.stage == "wave":
                compare190.wave(pool, args.write)
            else:
                compare190.direct(pool, args.gp, args.write)
