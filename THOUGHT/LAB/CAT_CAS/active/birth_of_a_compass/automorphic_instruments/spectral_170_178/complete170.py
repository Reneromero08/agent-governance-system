"""Recover a missing coordinate by suppressing the even part of a radial profile.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from band170 import COUNT, HERE, PRIMES, load, pins, previous, record, require
from observe170 import Locked, TEN, a, origin, ten_prefixes
from transfer_policy import c
from prime_observer import dirichlet_coefficients
from strict_match import signature_ok

COMPLETED = HERE/"completion.json"


def components(prefix, j):
    require(len(prefix) == 10 and PRIMES[10] == 31, "Only first ten")
    packet, receipt = previous.borrow(np.asarray(prefix, float), np.random.default_rng([538085, j]))
    # No missing factor can multiply 31 below n=512. The multiplier
    # runs only through 16 and is completely determined by this prefix.
    weights = dirichlet_coefficients(PRIMES[:10], packet, 16)
    on = np.arange(1, 17)*31
    direction = np.exp(-np.outer(a.LINE, np.log(on)))@weights
    base = a.Dirichlet(PRIMES[:10], packet).evaluate(a.LINE)
    spectrum = np.stack((base, direction))
    spectrum[:, [0, -1]] *= .5
    return spectrum, receipt


class Profile(a.Fit):
    def project(self, r, fixed=None):
        gamma = a.coarse_factors(r) if float(4*r).is_integer() else np.exp(
            a.gamma_log(self.line, r)-a.gamma_log(2.5, r).real)
        base, slope = ((self.spectrum*gamma)@self.kernel).real
        even = base+base[::-1]
        direction = slope+slope[::-1]
        square = float(direction@direction)
        if fixed is None:
            raw = -float(even@direction)/square if square else 0.
            value = float(np.clip(raw, -2., 2.))
        else:
            value = float(fixed)
        profile = base+value*slope
        denom = float(profile@profile)
        metric = float(np.linalg.norm(profile+profile[::-1])**2/denom) if denom else np.inf
        return metric, value

    def defect(self, r):
        return self.project(r)[0]


def infer(job):
    j, prefix = job
    spectrum, receipt = components(prefix, j)
    fit = Profile(c.SMALL, a.LINE, spectrum)
    r, defect = fit.fit(180)
    loss, value = fit.project(r)
    require(loss == defect and np.isfinite(loss), "Unstable fit")
    held, _ = Profile(c.CHECKS[.02], a.LINE, spectrum).project(r, value)
    model = Locked([*prefix, value], r, [538086, j])
    roots = model.roots(8, 3)
    ask = max(loss, held) > c.LIMIT or not signature_ok(roots, 3)
    return dict(fitted_r=r, value=value, training=loss, held_out=held, eight=roots,
                ask=ask, receipt=receipt, fit_calls=1)


def complete(workers):
    frozen = pins("COMPLETION.md", "complete170.py", "observe170.py", "ten.json")
    jobs = list(enumerate(ten_prefixes()))
    data = load(TEN)
    require(data["sources"] == origin() and len(jobs) == COUNT, "Panel mismatch")
    # The registered fallback already ran the unmodified narrow control
    # at every location. Require that before reusing it.
    require(all(r["10"]["fits"][-1]["step"] == .02 for r in data["rows"]), "Narrow control")
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, item in enumerate(pool.map(infer, jobs), 1):
            rows.append(item)
            if k % 20 == 0:
                print("Completion", k, flush=True)
    require(len(rows) == COUNT and frozen == pins(*frozen), "Drift")
    return dict(sources=frozen, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = complete(args.workers)
    record(COMPLETED, out, args.write)
    print("Extra measurements requested", sum(r["ask"] for r in out["rows"]))
