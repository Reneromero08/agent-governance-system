"""Independent construction of test panels and their physical controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
from random import Random

from shared import check
from panel import Panel
from relearn import basis
import switch

LOOPS = ("short", "edge", "long", "twin")


def cases():
    result = [dict(c, seed=c["seed"]+3000000, stream=c["stream"]+3000)
              for c in switch.subjects()]
    for n in (9, 11):
        for i in range(24):
            for kind in LOOPS:
                result.append(dict(size=n, kind=kind, sealed=kind == "twin",
                                   seed=17000000+100*n+i, stream=7000+100*n+i))
    Random(713002).shuffle(result)
    return result


def device(case):
    kind = case["kind"]
    if kind not in LOOPS:
        return switch.apparatus(case)
    n, seed = case["size"], case["seed"]
    d = Panel(6, seed, 1)
    d.size = n
    rng = Random(seed+110000)
    lines = basis(n, rng)
    offsets = [rng.randrange(16) for _ in range(n)]
    # Hold all hidden signal masks fixed across the three closing positions.
    offsets[7] = offsets[-1] = offsets[3]
    extra = rng.choice([m for m in range(1, 16) if m not in d.public])
    last = {"short": 3, "twin": 3, "edge": 7, "long": n-1}[kind]
    d.wires = [(offsets[i] ^ offsets[i+1], lines[i] ^ lines[i+1]) for i in range(n-1)]
    chord = offsets[0] ^ offsets[last] ^ (0 if case["sealed"] else extra)
    d.wires.append((chord, lines[0] ^ lines[last]))
    rng.shuffle(d.wires)
    return d


def prepare():
    schedule = cases()
    panels = [device(c) for c in schedule]
    initial = [dict(survey=d.survey(), trials=[]) for d in panels]
    twins = {}
    for i, c in enumerate(schedule):
        if c["kind"] in LOOPS:
            twins.setdefault(c["seed"], {})[c["kind"]] = i
    check(len(schedule) == 352 and len(twins) == 48, "Incomplete test")
    for group in twins.values():
        a, b, c, t = (group[k] for k in LOOPS)
        check(initial[a] == initial[t], "Twin is detectable")
        for j in (b, c):
            paired = list(zip(panels[a].wires, panels[j].wires, strict=True))
            check(sum(u != v for u, v in paired) == 1 and all(u[0] == v[0] for u, v in paired),
                  "More than one response changed")
    return schedule, panels, initial


def public(schedule, initial):
    return dict(streams=[c["stream"] for c in schedule],
                matrices=[{k: e["survey"][k] for k in ("lines", "response")} for e in initial])
