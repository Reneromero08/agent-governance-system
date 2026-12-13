"""Generate evidence from nulls and changes of relative phase on an eight-ray grid.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
from collections import Counter
from functools import cache
from itertools import product
import numpy as np

from basis import (ARITY, BOXES, EDGES, HOME, borrow, check, seal, source_hashes)
from incidence import coordinates

# Exact rays in eighths of a turn, including the diagonals. These
# pairs label directions. No distance from the origin is needed.
RAYS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
NULL = -1


def split(signs, turn):
    # Two unit phases per branch. Each is added to its reference.
    x, y = ((1+(1-2*int(z)))//2 for z in signs)
    a, b = RAYS[turn*2]
    return (x+a*y, b*y)


def ray(pair):
    if pair == (0, 0):
        return NULL
    return RAYS.index(tuple(int(x > 0)-int(x < 0) for x in pair))


def step(old, pulse, origin, reference):
    if old == NULL or pulse == NULL:
        return NULL
    return (old+pulse+origin-reference) % 8


@cache
def device(edges):
    # 0 and 1 are phases 0 and pi in the donor's own coordinates.
    # One reference population meets every edge in one endpoint.
    chart = coordinates(edges, 0)
    ref = BOXES.index(tuple(v for v in range(8) if chart[v].bit_count() % 2 == 0))
    dirty_input = np.array([[[int(v not in w) for v in edge] for w in BOXES]
                            for edge in edges], dtype=np.uint8)
    marks, receipt = borrow(dirty_input, 792310003)
    pulses = tuple(tuple(ray(split(bits, 1)) for bits in row) for row in marks)
    check(all(row[ref] in (0, 2) for row in pulses), "Invalid reference")
    return ref, pulses, receipt


def emit(edges, readings, origins=(), wrong_ref=False):
    # The observer sees relative direction or a null. It tracks
    # changes of ray class. It never computes a likelihood or norm.
    ref, pulses, _ = device(edges)
    rays, changes = (0,)*70, (0,)*70
    origins = origins or (0,)*len(readings)
    check(len(origins) == len(readings), "Shift length")
    for e, drift in zip(readings, origins):
        ref_shift = drift+pulses[e][ref]+int(wrong_ref)
        after = tuple(step(old, pulse, drift, ref_shift) for old, pulse in zip(rays, pulses[e]))
        changes = tuple(NULL if b == NULL else n+((b-a) & 1)
                        for a, b, n in zip(rays, after, changes))
        rays = after
    return changes, rays


def run(write=False):
    spec = []
    for turn in range(4):
        wrong = lost = 0
        for e, edge in enumerate(EDGES):
            for j, w in enumerate(BOXES):
                parts = [int(v not in w) for v in edge]
                a, b = split(parts, turn)
                wrong += a*a+b*b != int(ARITY[j, e])
                lost += a == b == 0 and int(ARITY[j, e]) > 0
        spec.append(dict(turn=turn, different=int(wrong), false_nulls=int(lost)))
    cases = wrong_reference = 0
    for old, drift, anchor, bits, turn in product(range(8), range(8), (0, 2),
                                                  product(range(2), repeat=2), (1, 3)):
        factor = split(bits, turn)
        pulse = ray(factor)
        after = step(old, pulse, drift, drift+anchor)
        k = 2-sum(bits)
        check((after == NULL) == (k == 0), "Null")
        if k:
            check((after-old)%2 == k-1, "Relative increment")
            faulty = step(old, pulse, drift, drift+anchor+1)
            wrong_reference += (faulty-old)%2 != k-1
        cases += 1
    check([s["different"] for s in spec] == [180, 0, 180, 0], "Wrong phase counts")
    check(wrong_reference == cases*3//4, "Fault not observed")
    rec = dict(hashes=source_hashes(HOME, ["incidence.json", "rays.py"]), turns=spec,
               cases=cases, wrong_reference=wrong_reference, sign_loan=device(tuple(EDGES))[2])
    seal("rays.json", rec, write)
    print("Relative phase", cases, "tests", spec, flush=True)
    return rec
