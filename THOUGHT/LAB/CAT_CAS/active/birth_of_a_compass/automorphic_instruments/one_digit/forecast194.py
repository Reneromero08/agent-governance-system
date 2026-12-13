"""Use the same 12 rounded inputs in three unassisted searches.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast194.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import ceil

import numpy as np

from band194 import ARMS, CEILING, WIDTH, P, check, finish, options, pins, require
from choose188 import blind_map, loan
from forecast188 import forecast
from joint192 import SOURCE, hecke
from reopen import search
from window import Dirichlet, ReflectionModel, fit_local, grid
from prime_observer import gamma_log
from profiles import BoundedContour
from enclose import Sine, isolate
from nodes41 import decide

LINKS = ("forecast194.py", *SOURCE, "forecast188.py", "MOVING.md", "band192.py",
         "../node_guard/enclose.py", "../spectral_170_178/guess170.py",
         "../spectral_150_160/ambiguity.py")
COUNT = 4*(CEILING-8)+1


def ge(x, k):
    """Compare a rational coefficient x with 7*k/sqrt(41) exactly."""
    if x < 0:
        return k < 0 and 41*x*x <= 49*k*k
    return k <= 0 or 41*x*x >= 49*k*k


def symbol(x):
    if 41*x*x > 42**2:
        return None
    return sum(ge(x, k) for k in range(-5, 6))


def messages(v):
    x, tol = Q(str(v)), Q(1, 100)
    cells = [j for j in range(12)
             if ge(x+tol, j-6) and (not ge(x-tol, j-5) if j < 11 else ge(tol-x, -6))]
    return dict(predicted=symbol(x), possible=cells)


def warnings(r, w):
    step = abs(Q(str(w["r"]))-Q(str(r)))
    return dict(edge=step >= Q("0.00999999"), H=hecke(w), margin=hecke(w, Q(1, 100)),
                D=Q(str(w["defect"])) > Q("0.000001"))


def span(r, arm):
    require(8 <= r <= CEILING and arm in ARMS, "Trial out of range")
    if arm == "moving":
        return ceil(8*r)+240
    return 8*(192 if arm == "legacy" else WIDTH)


def factors(r, half):
    line, _ = grid(WIDTH, 8)
    center = 8*WIDTH
    part = slice(center-half, center+half+1)
    z = np.exp(gamma_log(line[part], r)-gamma_log(2.5, r).real)
    z[[0, -1]] *= .5
    return z


cached = lru_cache(maxsize=3*COUNT)(factors)


class Sweep:
    """Same fit for every arm. Count the nine products per ordinate."""
    fit = ReflectionModel.fit

    def __init__(self, x, arm):
        self.arm = arm
        self.radius = 192 if arm == "legacy" else WIDTH
        line, self.kernel = grid(self.radius, 8)
        self.spectrum = Dirichlet(P, x).evaluate(line)
        self.calls = self.work = self.initial = 0
        self.smallest = np.inf

    def defect(self, r):
        h = span(r, self.arm)
        center = 8*self.radius
        require(h <= center, "Cut beyond allocated window")
        part = slice(center-h, center+h+1)
        f = cached if float(4*r).is_integer() else factors
        z = ((self.spectrum[part]*f(float(r), h))@self.kernel[part]).real
        self.calls += 1
        self.work += self.kernel[part].size
        if self.calls <= COUNT:
            require(4*r == 31+self.calls, "Initial trial order")
            self.initial = self.work
        norm = z@z
        self.smallest = min(self.smallest, float(norm)**.5)
        return float(np.linalg.norm(z+z[::-1])**2/norm) if norm > 0 else np.inf

    def cost(self):
        return dict(calls=self.calls, initial=self.initial, total=self.work,
                    minimum_norm=self.smallest, full_width=self.calls*9*(16*WIDTH+1))


def predict(x, arm, contour):
    y, receipt = loan([q/10**6 for q in x])
    model = Sweep(y, arm)
    r, loss = search(model, CEILING)
    w = fit_local(y, r, 224 if arm == "legacy" else WIDTH, 8)
    require(np.isfinite([w["defect"], w["r"], *w["raw"]]).all(), "Nonfinite estimate")
    answer = dict(receipt=receipt, global_r=r, loss=loss, wide=w)
    return dict(**forecast(y, answer, contour), warnings=warnings(r, w),
                message=messages(w["raw"][0]), cost=model.cost())


def fit(args):
    src = pins(*LINKS)
    data = check("public.json")
    packets = data["packets"]
    require(tuple(data["primes"]) == P and len(packets) >= 10 and
            all(len(x) == 12 and all(type(y) is int for y in x) for x in packets), "Inputs")
    contour = BoundedContour.build(1.50, 1216)
    output = {}
    for arm in ARMS:
        output[arm] = blind_map(lambda x: predict(x, arm, contour), packets, args)
        print(arm, len(output[arm]), "complete", flush=True)
    finish("predictions.json", src, args.write, rows=output)


def match(write):
    src = pins(*LINKS, "predictions.json", "waves.json")
    banks = check("predictions.json")["rows"]
    wave = [w["first_three"] for w in check("waves.json")["forms"]]
    pairs = {a: decide(wave, [f["triple"]["roots"] for f in banks[a]]) for a in ARMS}
    finish("matches.json", src, write, matches=pairs)


def fourth(write):
    src = pins(*LINKS, "predictions.json", "matches.json")
    require(set(check("matches.json")["matches"]) == set(ARMS), "Pairings not sealed")
    banks = check("predictions.json")["rows"]
    out = {}
    for a in ARMS:
        out[a] = []
        for row in banks[a]:
            q = isolate(Sine(row["b"]), row["screen"], 4)
            require(q["resolved"][:3] == row["triple"]["resolved"], "Triple drift")
            out[a].append(q)
    finish("fourths.json", src, write, rows=out)


if __name__ == "__main__":
    args = options(__doc__, ("fit", "match", "fourth"))
    if args.stage == "fit":
        fit(args)
    elif args.stage == "match":
        match(args.write)
    else:
        fourth(args.write)
