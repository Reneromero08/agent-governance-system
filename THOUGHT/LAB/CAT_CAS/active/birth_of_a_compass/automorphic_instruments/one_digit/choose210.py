"""Choose a single gas site using predicted separations against all four prefixes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh choose210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q

from band210 import check, committed, finish, options, pins, require, routed
from feedback208 import correct
from four208 import prepare
from gas_gap208 import CUTS, PRIMES, SITES, point
from gas196 import pairs, POINTS

FIXED = (5, 6)
LENGTHS = tuple(str(PRIMES[n-1]) for n in CUTS)
INPUTS = ("eleven", "predictions", "extension", "four", "fifth")
SOURCES = ("choose210.py", "gas_gap208.py", "gas_boxes208.py", "gas196.py",
           "feedback208.py", "FEEDBACK208.md", "GAP208.md", "four208.py", "four_box208.py",
           "pairbox206.py", "missing208.py", "gauge208.py", "grade206.py",
           "predict208.py", "choose188.py", *(s+".json" for s in INPUTS))


def distance(p, w):
    a, b = map(Q, p)
    x, y = map(Q, w)
    require(x*x+y*y > 0, "Zero normalization")
    return ((a-x)**2+(b-y)**2)/(x*x+y*y)


def select(matrix):
    require(len(matrix) == 7 and all(len(v) == 4 and min(v) >= 0 for v in matrix), "Incomplete point bank")
    minima = list(map(min, matrix))
    return dict(maximin=max(range(7), key=minima.__getitem__),
                last=max(range(7), key=lambda j: matrix[j][-1]),
                restricted=max(FIXED, key=minima.__getitem__),
                worst=list(map(str, minima)), squared=[list(map(str, v)) for v in matrix])


def products(packet, extension, four, fifth):
    old = extension["product"]["weights"]
    require(len(old) == 25 and old[:11] == [v/1e6 for v in packet], "Eleven inputs changed")
    late = [float(Q(four["late"][str(p)]["point"])) for p in (89, 97, 101, 103)]
    extra = float(Q(fifth["test"]["next107"]["point"]))
    full = [*old[:23], *late, extra]
    return {str(PRIMES[n-1]): point((old if n <= 25 else full)[:n]) for n in CUTS}


def forecast(packet, wave, extension, four, fifth, cells):
    if wave["abstained"] or not extension or not extension["product"] or not four["late"] or not (
            fifth["test"] and fifth["test"]["next107"]):
        return None
    predicted = products(packet, extension, four, fifth)
    matrix = [[distance(predicted[k][j], w) for k in LENGTHS] for j, w in enumerate(wave["ratios"])]
    return dict(**select(matrix), products=predicted, correction=correct(four, fifth, cells))


def collect():
    data = {s: check(s+".json") for s in INPUTS}
    require(tuple(data["eleven"]["primes"]) == PRIMES[:11] and
            data["predictions"]["points"] == data["extension"]["points"] == pairs(POINTS[1:])
            and tuple(complex(x/2, y) for x, y in SITES) == POINTS
            and SITES[-2:] == ((5, 50), (5, 100)), "Wrong order of observations")
    with routed():
        _, cells = prepare()
    return [forecast(*inputs) for inputs in zip(data["eleven"]["packets"], data["predictions"]["rows"]["fixed"],
             *(data[key]["rows"] for key in ("extension", "four", "fifth")), cells, strict=True)]


def run(write):
    committed("four")
    src = pins(*SOURCES)
    rows = collect()
    for key in ("maximin", "last", "restricted"):
        print(key, Counter(t[key] if t else None for t in rows))
    finish("choices.json", src, write, sites=SITES[1:], lengths=LENGTHS, rows=rows,
           scope="Each packet chooses before any reference is read. Stored products use the late "
           "four-reading point and the fifth 107 estimate. Corrections are separate forecasts.")


if __name__ == "__main__":
    run(options(__doc__).write)
