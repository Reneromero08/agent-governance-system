"""Independently rebuild the paired histories, map margins, decisions and training search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_memory.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
import sys

import numpy as np

from panels import HERE, POLICY, digest, require
sys.path.insert(0, str(HERE.parent / "online_map"))
from inspect_online import (START, after, aligned, check_panel, revise, schedule as old_schedule, start)

T, U = 16000000000, 65536
A = 16*T*T
SIZE = A*U**2
BASE = (0, 0, 1)
NAMES = ["learned", "delayed"] + ["r%d" % i for i in range(17)] + ["flat", "half", "full"]


def cuts(s):
    rng = np.random.default_rng(2700000000+s)
    if s < 1100:
        x, y = map(int, rng.integers(20, 29, size=2))
    else:
        p, q = map(int, rng.integers(0, 14, size=2))
        x, y = (14+p if p < 6 else 23+p), (8+q if q < 12 else 17+q)
    return 16+x, 16+x+y, rng.integers(0, 2, size=80)


def fraction(state):
    g, v, den = state
    b = v+den*T*T
    div, rem = divmod((b+g)*(U//2), b)
    return min(U, max(0, div+int(2*rem >= b)))


def accumulate(state, retention, sample, variance):
    # Always expand the base-16 scale, even on complete resets.
    g, v, z = state
    return g*retention+(sample*z << 4), v*retention+(variance*z << 4), z << 4


@dataclass(frozen=True)
class Sample:
    residual: int
    local: int
    gain: int
    variance: int
    label: int
    err: int
    cross: int
    fingerprint: tuple

    def loss(self, w):
        return self.err*U*U+2*self.cross*U*w+self.variance*w*w


def feature(anchor, p, j, y, truth):
    m = sum(p)//16
    d = [x-m for x in p]
    spread = sum(x*x for x in p)-16*m*m
    a = m-T*int(((anchor >> j) & 1) == y)
    g = -16*d[j]*(2*a+d[j])
    label = 0 if 4*g < -A else 1 if g < 0 else 2 if 8*g < A else 3
    # The first five fields suffice for training. Only the independent
    # evaluator computes full-label losses from the last fields.
    differences = truth ^ anchor
    err = differences.bit_count()*m*m+(16-differences.bit_count())*(m-T)**2
    cross = T*sum(v for k, v in enumerate(d) if differences >> k & 1)
    return Sample(a, d[j], g, spread, label, err, cross, (anchor, m, d))


def histories(split):
    train = split == "train"
    base, count = (1000, 4) if train else (1100, 5)
    raw = iter(map(json.loads, (HERE / f"{split}_raw.jsonl").read_bytes().splitlines()))
    paid = iter(map(json.loads, (HERE / f"{split}_paid.jsonl").read_bytes().splitlines()))
    for s in range(base, base+32):
        a, b, _, _ = old_schedule(s)
        first, second, flags = cuts(s)
        warm = START
        paths = [[] for _ in range(count)]
        for i in range(96):
            row = next(raw)
            words, cols = check_panel(row, s, i, a, b)
            public, pairs = next(paid)
            require(row["public"] == public, "Different public view")
            if i < 16:
                j = row["q"]
                y = words[a] >> j & 1
                require(pairs == [[j, y]], "Warmup purchase")
                warm = revise(warm, cols[j], y)
                if i == 15:
                    ref = warm.index(max(warm[:96]))
                    states = [start(warm, "partial")]*count
                continue
            middle = first <= i < second
            modes = [middle, not middle, False, True, flags[i-16] == 0]
            require(len(pairs) == count, "Budget mismatch")
            for h, (j, y) in enumerate(pairs):
                shuffled = modes[h]
                truth = row["truth"][int(shuffled)]
                prior, p = aligned(states[h], "partial", cols, ref)
                require(j == row["mapped" if shuffled else "q"] and y == truth >> j & 1,
                        "Purchase mismatch")
                paths[h].append(feature(words[ref], p, j, y, truth))
                states[h] = after("partial", prior, cols[j], ref, y)
        yield s, ref == a, first-16, second-16, paths
    require(next(raw, None) is None and next(paid, None) is None, "Trailing observations")


def selection():
    # Recode each paid error as a quadratic, and rebuild every candidate
    # even if it never wins. The hidden face fields never enter this loss.
    batches, references = [], 0
    for _, hit, _, _, paths in histories("train"):
        references += hit
        for path in paths:
            batches.append([(x.residual*U, x.local, x.gain, x.variance, x.label) for x in path])
    def trial(t):
        total = 0
        for path in batches:
            memory = BASE
            for a, d, gain, v, label in path:
                w = fraction(memory)
                total += a*a+w*d*(2*a+w*d)
                memory = accumulate(memory, t[label], gain, v)
        return total
    losses = {t: trial(t) for t in product((0, 4, 8, 12, 16), repeat=4)}
    grid = min((v, k) for k, v in losses.items())
    for k in range(17):
        losses[(k,)*4] = trial((k,)*4)
    single = min((v, t[0]) for t, v in losses.items() if len(set(t)) == 1)
    raw = json.loads((HERE / "search.json").read_bytes())
    require(raw == [[list(t), losses[t]] for t in sorted(losses)], "Search mismatch")
    model = json.loads(POLICY.read_bytes())
    require(grid == (model["loss"], tuple(model["table"])) and
            single == (model["fixed_loss"], model["constant"]), "Wrong minimizer")
    print("Independent training search", len(losses), "distinct candidates", flush=True)
    return references, grid[1], single[1]


def rebuild(paths, table, log, commitment):
    memory, last = [[BASE]*19 for _ in paths], [12]*len(paths)
    sequences = [[] for _ in paths]
    for i in range(80):
        actions = next(log)
        require(len(actions) == len(paths), "Action count differs")
        for arm, history in enumerate(paths):
            x = history[i]
            w = [fraction(st) for st in memory[arm]]+[0, U//2, U]
            encoded = json.dumps([*x.fingerprint, w], separators=(",", ":"))
            commitment.update((encoded+"\n").encode("ascii"))
            r = table[x.label]
            require(actions[arm] == w[:19]+[r, x.label, x.gain, x.variance], "Action differs")
            rates = [r, last[arm]]+list(range(17))
            last[arm] = r
            memory[arm] = [accumulate(st, k, x.gain, x.variance)
                           for st, k in zip(memory[arm], rates, strict=True)]
            c = {name: x.loss(k) for name, k in zip(NAMES, w, strict=True)}
            c.update(n=1, retained=r, rapid=int(r < 5), reset=int(not r), weight=w[0])
            sequences[arm].append((c, w))
    return sequences
