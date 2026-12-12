"""Independent checks of the frozen instrument, walks and minimum length.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesis of reversible instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter, deque
from hashlib import sha256
from random import Random

from device import STATES, require
from blind import graph, recognize
from census import reference
from evaluate import cuts
from world import base_edges, navigation, walk


def minimum(k):
    """BFS on linear parts. Wire order is source, k borrowed bits, target."""
    identity = tuple(1 << i for i in range(k+2))
    goal = (*identity[:-1], identity[-1] ^ 1)
    queue = deque([identity])
    shortest = {identity: ()}
    while queue:
        rows = queue.popleft()
        for i in range(k+1):
            nxt = list(rows)
            nxt[i+1] ^= nxt[i]
            nxt = tuple(nxt)
            if nxt not in shortest:
                shortest[nxt] = shortest[rows] + (i,)
                queue.append(nxt)
    lengths = Counter(map(len, shortest.values()))
    return dict(word=shortest[goal], length=len(shortest[goal]), layers=dict(lengths),
                linear_actions=len(shortest))


def map_witness(dev, witness):
    chain = [dev.s, *range(4, 4+dev.k), dev.t]
    return tuple(dev.wires.index((1 << chain[i], chain[i+1])) for i in witness)


def observe(dev, path, word):
    old, joint = [], []
    for j, x in enumerate(path):
        before = dev.old(x, "walk")
        after, z = dev.trial(x, j % len(dev.dirts), word, "walk")
        require((z >> 4) == j % len(dev.dirts), "Loan changed on walk")
        old.append(before)
        joint.append((before, after))
    g = graph(joint)
    codes = {m: recognize(g, m) for m in "AB"}
    return old, joint, g, codes


def geometry(dev, word, i):
    """Score only after both fits, on a held-out stream from each matched world."""
    rng = Random(dev.seed + 200000)
    start = rng.choice(STATES)
    directions = rng.choices(range(4), k=2048)
    edge = base_edges(4)[i % 16]
    worlds = (set(), {edge})
    paths = [walk(start, directions, 4, switches) for switches in worlds]
    fits = [observe(dev, path, word) for path in paths]
    out = dict(edge=edge, same_old=fits[0][0] == fits[1][0])
    truth = cuts([tuple((x >> j) & 1 for j in range(4)) for x in STATES])
    for name, switches, path, (_, joint, g, codes) in zip(
            ("cube", "twin"), worlds, paths, fits, strict=True):
        keys = dict(zip(path, joint, strict=True))
        require(all(keys[x] == q for x, q in zip(path, joint, strict=True)), "Unstable token")
        gold = navigation(4, switches)
        require(reference(gold) == (name == "cube"), "Control construction failed")
        complete = len(keys) == len(g) == 16 and g == {
            keys[x]: {keys[y] for y in gold[x]} for x in STATES}
        correct = {}
        for method, code in codes.items():
            if name == "cube":
                correct[method] = bool(complete and code and
                                       cuts([code[keys[x]] for x in STATES]) == truth)
            else:
                correct[method] = complete and code is None
        out[name] = dict(complete=complete, correct=correct, vertices=len(g),
                         edges=sum(map(len, g.values()))//2,
                         stream=sha256(repr(joint).encode("ascii")).hexdigest())
    out["passed"] = out["same_old"] and all(all(out[m]["correct"].values())
                                            for m in ("cube", "twin"))
    return out
