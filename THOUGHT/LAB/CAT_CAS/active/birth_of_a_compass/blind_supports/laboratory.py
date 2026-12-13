"""Hidden laboratory panels and coupled per-cell draws, isolated from the reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 discover a minimum common decision from incomplete faulty calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting
"""
from random import Random

from evidence import EXTERIOR, SYMBOLS, check


def alternating(m, width):
    return [i+j for i in range(0, m, width)
            for j in list(range(1, width, 2))+list(range(0, width, 2))]


def world(m, width, seed, other="path"):
    """The designated rows are known. No ordering or label alignment is sent."""
    rng = Random(seed)
    names = rng.sample(range(2, m+2), m)
    table = [[3 if i == p else 4 for i in range(m+2)] for p in range(m+2)]
    cells = {}
    for p, order in enumerate((list(range(m)), alternating(m, width))):
        table[p][1-p] = EXTERIOR
        letters = rng.sample(range(SYMBOLS), SYMBOLS)
        for pos, j in enumerate(order):
            a, b = pos, pos+1
            if p == 1 and other == "cycle":
                b %= m
            if p == 1 and other == "cliques":
                a, b = pos//3, m+pos
            if p == 1 and other == "disjoint":
                a, b = 2*pos, 2*pos+1
            pair = [letters[a], letters[b]]
            rng.shuffle(pair)
            i = names[j]
            cells[p, i] = tuple(pair)
            table[p][i] = (4 << pair[0]) | (4 << pair[1])
    return table, cells


class Stream:
    def __init__(self, cells, seed, bias, poison, loan):
        self.cells = cells
        self.sources = {key: Random(1000*seed+100*key[0]+key[1]) for key in cells}
        self.bias, self.poison, self.loan = bias, poison, loan
        self.used = dict.fromkeys(cells, 0)
        self.bad = 0

    def read(self, p, i):
        cell = self.cells[p, i]
        rng = self.sources[p, i]
        level = rng.randrange(8)
        x = cell[int(level < self.bias)]
        if self.poison == (p, i, self.used[p, i]):
            x = rng.choice([j for j in range(SYMBOLS) if j not in cell])
            self.bad += 1
        self.used[p, i] += 1
        raw, = self.loan.rig.store((bytes([x]),))
        check(raw == bytes([x]), "Signal transport")
        return raw[0]
