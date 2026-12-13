"""Compare mandatory wide fits with two diagnostics on the same public coefficients.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B joint192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import numpy as np

from band192 import CEILING, P, check, finish, options, pins, require
from digitbase import H
from choose188 import INPUT, blind_map, loan, pick
from reopen import LIMIT, initialize, search
from window import Dirichlet, ReflectionModel, fit_local, grid

SOURCE = ("joint192.py", "reopen.py", *INPUT)


def hecke(w, eps=Q(0)):
    return [p for p, y in zip((41, 43, 47), w["raw"], strict=True)
            if p*max(Q(0), abs(Q(str(y)))-eps)**2 > (p+1)**2]


def global_wide(x):
    y, receipt = loan(x)
    line, kernel = grid(224, 8)
    spec = Dirichlet(P, y).evaluate(line)
    spec[[0, -1]] *= .5
    r, error = search(ReflectionModel(kernel, line, spec), CEILING)
    w = fit_local(y, r, 224, 8)
    require(np.isfinite([w["defect"], w["r"], *w["raw"]]).all(), "Nonfinite fit")
    return dict(receipt=receipt, global_r=r, loss=error, wide=w)


def schedule(x, controls):
    base = initialize(x, CEILING)
    local = base["wide"]
    bad = hecke(local)
    high = local["defect"] > LIMIT
    restart = high or bool(bad)
    # The control also needs a wide solution on packets with no trigger.
    other = global_wide(x) if restart or controls else None
    joint = residual = "original"
    if restart:
        new = other["wide"]
        if high and new["defect"] < local["defect"]:
            residual = "wide"
        if (bool(hecke(new)), new["defect"]) < (bool(bad), local["defect"]):
            joint = "wide"
    selected = dict(original="original", wide="wide", joint=joint, residual=residual)
    if not controls:
        selected = dict(joint=joint)
    return dict(original=base, wide=other, H=bad, D=high, margin=hecke(local, Q(1, 100)),
                selected=selected)


def choose(packet):
    x = np.array([q/10**6 for q in packet])
    plan = schedule(x, True)
    anchor = (plan["wide"]["global_r"] if plan["selected"]["joint"] == "wide"
              else plan["original"]["narrow"]["r"])
    spans = []
    for step in H*np.eye(len(P)):
        a, b = [fit_local(v, anchor, 224, 8) for v in (x+step, x-step)]
        spans.append(a["raw"][2]-b["raw"][2])
    return dict(**plan, anchor=anchor, spans=spans, request=dict(two=2, refit=int(P[pick(spans)])))


if __name__ == "__main__":
    args = options(__doc__)
    source = pins(*SOURCE)
    public = check("public.json")
    require(tuple(public["primes"]) == P and len(public["packets"]) >= 10, "Input labels")
    rows = blind_map(choose, public["packets"], args)
    finish("choices.json", source, args.write, rows=rows)
