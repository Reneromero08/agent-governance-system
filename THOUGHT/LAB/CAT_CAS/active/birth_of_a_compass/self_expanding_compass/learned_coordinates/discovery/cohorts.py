"""Build unseen devices after sealing the actor, with signal twins and paired limits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from random import Random

from common import check, residual, span
from devices import device as graph
from panel import Panel
from relearn import basis, rotate

CORE = ("legal", "long", "three", "four")


def schedule():
    cases = []
    for i in range(24):
        for kind in ("legal", "long", "twin"):
            if kind != "twin" or i < 12:
                cases.append(dict(kind=kind, size=12, seed=28310000+i, stream=91000+i,
                                  sealed=kind == "twin"))
        for dim in (3, 4):
            cases.append(dict(kind="three" if dim == 3 else "four", size=9+(i//2)%4,
                              seed=28320000+1000*dim+i, stream=92000+1000*dim+i, sealed=False))
    for i in range(12):
        cases.append(dict(kind="stress", size=(6, 9, 11, 9)[i%4],
                          seed=28330000+i, stream=99000+i, sealed=False))
    Random(28340000).shuffle(cases)
    return cases


def device(c):
    seed, n, kind = c["seed"], c["size"], c["kind"]
    if kind == "stress":
        return graph(dict(c, kind="dense" if seed%4 == 3 else "mixed"))
    lab = Panel(6, seed, 1)
    lab.size = n
    rng = Random(seed+9330)
    rows = basis(n, rng)
    if kind in ("legal", "long", "twin"):
        # Three nonempty dual classes, with no individual giveaway from
        # single omissions. Only one response differs within each pair.
        j = 4 if kind == "long" else seed % 4
        rows += [residual(rows, range(9)), residual(rows, range(j, n))]
    else:
        # A path with interval chords, or arbitrary distinct binary mixtures.
        extra = 3 if kind == "three" else 4
        added = []
        while len(added) < extra:
            if seed % 2:
                mask = rng.randrange(1, 1 << n)
            else:
                start, stop = sorted(rng.sample(range(n+1), 2))
                mask = (1 << stop)-(1 << start)
            if mask.bit_count() > 1 and mask not in added:
                added.append(mask)
        rows += [rotate(v, rows) for v in added]
    signal = [rng.randrange(16) for _ in rows]
    if c["sealed"]:
        latent = Random(seed+1122)
        coeff = [latent.randrange(16) for _ in range(n)]
        signal = [residual(coeff, [k for k in range(n) if r & (1 << k)]) for r in rows]
    lab.wires = list(zip(signal, rows, strict=True))
    rng.shuffle(lab.wires)
    check(span(rows) == n and len(set(rows)) == len(rows), "Changed generating rank")
    return lab


def prepare():
    cases = schedule()
    devices = [device(c) for c in cases]
    initial = [dict(survey=d.survey(), trials=[]) for d in devices]
    pairs = {}
    for i, c in enumerate(cases):
        if c["kind"] in ("legal", "long", "twin"):
            pairs.setdefault(c["seed"], {})[c["kind"]] = i
    check(len(pairs) == 24 and len(cases) == 120, "Cohort changed")
    for pair in pairs.values():
        a, b = pair["legal"], pair["long"]
        wires = list(zip(devices[a].wires, devices[b].wires, strict=True))
        check(all(x[0] == y[0] for x, y in wires) and sum(x != y for x, y in wires) == 1,
              "Mismatched presentation")
        if "twin" in pair:
            check(initial[a] == initial[pair["twin"]], "Exposed sealed signal")
    return cases, devices, initial


def public(initial):
    return [dict(lines=ep["survey"]["lines"], response=ep["survey"]["response"]) for ep in initial]
