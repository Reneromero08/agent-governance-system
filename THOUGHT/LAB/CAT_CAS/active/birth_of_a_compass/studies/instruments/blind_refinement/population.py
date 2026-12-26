"""Private source of anonymous comparisons. No arithmetic enters the learner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
from math import lcm, prod
from pathlib import Path
from random import Random
import sys
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"selective_resolution"))
from run import require, tape_state, transfer, receipt

SEEDS = tuple(range(872101, 872109))
MAIN = tuple(range(2, 98))
REPLACED = tuple(m for m in MAIN if m != 94)+(101,)


class Device(NamedTuple):
    widths: tuple
    flips: bytes

    def measure(self, shift):
        return bytes((shift % m == 0) ^ f for m, f in zip(self.widths, self.flips, strict=True))


def device(widths, rng):
    return Device(tuple(rng.sample(widths, len(widths))), rng.randbytes(len(widths)).translate(
        bytes(i & 1 for i in range(256))))


def powers(widths):
    axes = {}
    for m in widths:
        p = next(k for k in range(2, m+1) if m % k == 0)
        r = m
        while r % p == 0:
            r //= p
        if r == 1:
            axes[m] = p
    return axes


def levels(widths):
    axis = list(powers(widths).values())
    return tuple((p, axis.count(p)) for p in sorted(set(axis)))


def private_rows(board, seed):
    """Examples are drawn with replacement, excluding designated tests."""
    dims = levels(board.widths)
    period = lcm(*board.widths)
    witnesses = tuple(board.measure(s) for m, p in sorted(powers(board.widths).items())
                      for s in (m//p, m))
    reserved = set(witnesses)

    def batch(n, stream, rich, excluded):
        rng = Random(seed+stream)
        rows = []
        while len(rows) < n:
            shift = (prod(p**rng.randrange(depth+1) for p, depth in dims) if rich
                     else rng.randrange(1, period+1))
            row = board.measure(shift)
            if row not in excluded:
                rows.append(row)
        return tuple(rows)

    rich = batch(2048, 100, True, reserved)
    uniform = batch(2048, 200, False, reserved)
    excluded = set(rich) | set(uniform) | reserved
    test = dict(rich=batch(256, 300, True, excluded),
                uniform=batch(256, 400, False, excluded), witness=witnesses)
    return rich, uniform, test


def scramble(rows, seed):
    rng = Random(seed)
    columns = []
    for col in zip(*rows):
        shuffled = list(col)
        rng.shuffle(shuffled)
        require(sum(shuffled) == sum(col), "Changed frequency")
        columns.append(shuffled)
    return tuple(map(bytes, zip(*columns)))


def transport(rows, rng, tape):
    n = len(rows[0])
    data = transfer(b"".join(rows), rng, tape)
    return tuple(data[i:i+n] for i in range(0, len(data), n))


def cases(seed, tape):
    rng = np.random.default_rng(seed)
    for replaced, widths in enumerate((MAIN, REPLACED)):
        source = seed+replaced*10000
        board = device(widths, Random(source))
        rich, uniform, tests = private_rows(board, source)
        rich = transport(rich, rng, tape)
        tests = {k: transport(v, rng, tape) for k, v in tests.items()}
        if replaced:
            yield "replacement", board, rich, tests
        else:
            yield "rich", board, rich, tests
            yield "short", board, rich[:96], tests
            yield "uniform", board, transport(uniform, rng, tape), tests
            yield "scrambled", board, transport(scramble(rich, source+500), rng, tape), tests
