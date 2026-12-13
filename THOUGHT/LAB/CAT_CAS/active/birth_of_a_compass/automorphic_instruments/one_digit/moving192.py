"""Trim the Mellin tails independently for each spectral parameter in the full scan.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B moving192.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from functools import lru_cache
from math import ceil

import numpy as np

from band192 import CEILING, P, require
from digitbase import check, finish, options, pins
from joint192 import SOURCE
from choose188 import blind_map, loan
from forecast188 import forecast
from reopen import search
from window import Dirichlet, ReflectionModel, fit_local, grid
from prime_observer import gamma_log
from profiles import BoundedContour
from enclose import Sine, isolate
from nodes41 import decide

LINKS = ("MOVING.md", "moving192.py", "band192.py", "forecast188.py", "JOINT.md", "NEIGHBORS.md",
         "extra192.py", "t192_public.json", "x192_public.json", "../node_guard/enclose.py",
         *(s for s in SOURCE if s != "public.json"))
LINE, KERNEL = grid(224, 8)
CENTER = len(LINE)//2
COUNT = 4*(CEILING-8)+1


def window(r):
    require(8 <= r <= CEILING, "Trial outside full search")
    n = ceil(8*r)+240
    require(n <= CENTER, "Need a longer grid")
    return slice(CENTER-n, CENTER+n+1)


def weights(r):
    part = window(r)
    gamma = np.exp(gamma_log(LINE[part], r)-gamma_log(2.5, r).real)
    gamma[[0, -1]] *= .5
    return gamma


lattice = lru_cache(maxsize=COUNT)(weights)


class Moving:
    # Reuse the full scanning and refinement procedure. Only the integrand
    # evaluation changes. Track all evaluations, including the endpoints.
    fit = ReflectionModel.fit

    def __init__(self, packet):
        series = Dirichlet(P, packet)
        self.spectrum = series.evaluate(LINE)
        self.mass = float(abs(series.coeff) @ np.exp(-2.5*series.log_n))
        self.work = self.initial = self.calls = 0
        self.minimum_norm = np.inf

    def defect(self, r):
        part = window(r)
        gamma = lattice(float(r)) if float(4*r).is_integer() else weights(r)
        h = ((self.spectrum[part]*gamma)@KERNEL[part]).real
        self.calls += 1
        self.work += KERNEL[part].size
        if self.calls <= COUNT:
            require(4*r == self.calls+31, "Coarse grid order")
            self.initial = self.work
        den = h@h
        self.minimum_norm = min(self.minimum_norm, float(den)**.5)
        return float(np.linalg.norm(h+h[::-1])**2/den) if den > 0 else np.inf

    def report(self):
        return dict(calls=self.calls, mass=self.mass, minimum_norm=self.minimum_norm,
                    initial=self.initial, fixed_initial=COUNT*KERNEL.size,
                    work=self.work, fixed_work=self.calls*KERNEL.size)


def fit(args):
    src = pins(*LINKS)
    packets = []
    for suffix in ("t192", "x192"):
        public = check(suffix+"_public.json")
        require(tuple(public["primes"]) == P, "Input order")
        packets.extend(public["packets"])
    contour = BoundedContour.build(1.50, 1216)

    def predict(x):
        y, receipt = loan([q/10**6 for q in x])
        model = Moving(y)
        r, loss = search(model, CEILING)
        w = fit_local(y, r, 224, 8)
        require(np.isfinite([w["defect"], w["r"], *w["raw"]]).all(), "Nonfinite result")
        fitted = dict(receipt=receipt, global_r=r, loss=loss, wide=w)
        return dict(**forecast(y, fitted, contour), cost=model.report())

    result = blind_map(predict, packets, args)
    print("States", len(result), "work", result[0]["cost"])
    finish("moving_predictions.json", src, args.write, rows=result)


def match(write):
    src = pins(*LINKS, "moving_predictions.json", "t192_waves.json", "x192_waves.json")
    waves = check("t192_waves.json")["forms"]+check("x192_waves.json")["forms"]
    rows = check("moving_predictions.json")["rows"]
    pairs = decide([w["first_three"] for w in waves], [r["triple"]["roots"] for r in rows])
    finish("moving_matches.json", src, write, matches=pairs)


def fourth(write):
    src = pins(*LINKS, "moving_predictions.json", "moving_matches.json")
    check("moving_matches.json")
    final = []
    for row in check("moving_predictions.json")["rows"]:
        z = isolate(Sine(row["b"]), row["screen"], 4)
        require(z["resolved"][:3] == row["triple"]["resolved"], "Triple drift")
        final.append(z)
    finish("moving_fourths.json", src, write, rows=final)


if __name__ == "__main__":
    args = options(__doc__, ("fit", "match", "fourth"))
    if args.stage == "fit":
        fit(args)
    elif args.stage == "match":
        match(args.write)
    else:
        fourth(args.write)
