"""Make paired presentations of three unseen graphs and an unstructured stress set.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from random import Random

from labio import check
from ledger import span
from panel import Panel, parity
from relearn import basis, rotate


def schedule():
    rows = []
    streams = list(range(64))
    Random(109271).shuffle(streams)
    for j, n in enumerate((6, 9, 11, 9)):
        for i in range(16):
            for kind in (("ordinary", "mixed") if j < 3 else ("dense",)):
                rows.append(dict(size=n, seed=8120000+100*j+i, sealed=i >= 12, kind=kind,
                                 stream=streams[16*j+i]))
    Random(1021209).shuffle(rows)
    return rows


def edge_masks(n):
    if n == 6:
        pairs = [(k+i, k+(i+1) % 3) for i in range(3) for k in (0, 3)]
        pairs.extend((i, i+3) for i in range(3))
    elif n == 9:
        pairs = [(i, i+1) for i in range(9) if i % 3 < 2]
        pairs.extend((i, i+3) for i in range(6))
    else:
        check(n == 11, "Unknown graph")
        pairs = [(i, (i+1) % 11) for i in range(11)]
        pairs.extend((i, i+5) for i in range(5))
    return [(1 << i) ^ (1 << j) for i, j in pairs]


def device(case):
    n, seed, kind = case["size"], case["seed"], case["kind"]
    check(kind in ("ordinary", "mixed", "dense"), "Unknown presentation")
    # The original Panel creates anonymous states, codes and pilots.
    # All original wiring is replaced before the first observation.
    d = Panel(6, seed, 1)
    d.size = n
    rng = Random(seed+1081000)
    if kind == "dense":
        check(n == 9, "Dense control has nine lines")
        base = rng.sample(range(1, 1 << n), 14)
    else:
        names = rng.sample([1 << k for k in range(n)], n)
        base = [rotate(e, names) for e in edge_masks(n)]
    hidden = [rng.getrandbits(n) for _ in range(4)]
    wires = []
    for m in base:
        signal = rng.randrange(16)
        if case["sealed"]:
            # An arbitrary linear map of loan contrasts plus the public bit.
            signal = sum(parity(m & v) << k for k, v in enumerate(hidden))
            if rng.getrandbits(1):
                signal ^= d.public[0]
        wires.append((signal, m))
    rng.shuffle(wires)
    d.wires = wires
    if kind == "mixed":
        mixing = basis(n, Random(971020+seed))
        check(span(mixing) == n, "Lost a direction")
        d.wires = [(a, rotate(m, mixing)) for a, m in wires]
        d.dirt.seed(seed+9277000)
    return d
