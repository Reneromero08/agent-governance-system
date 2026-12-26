"""Compare the first useful joint observation with every old pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from fractions import Fraction as F
from itertools import combinations, islice, product
from math import comb, prod

import numpy as np

from origin_source import HOME, PINS, check, seal, source_hashes
from detector import SAME, DISTINCT, DEN

WORDS = comb(22, 8)
BROKEN = (81, 18, 18, 4)
BASE = 121


def choose(k):
    return F(comb(22-k, 8-k), WORDS)


def cell(observed, latent):
    return prod(2+28*x if y else 65-28*x for y, x in zip(observed, latent))


def counts():
    # Work in physical coordinates. The named sites can have three
    # kinds of overlap with a moving directed pair, up to relabeling.
    cases = [(1, 2), (2, 2), (11, 11)]
    hist = np.zeros((3, 16), dtype=np.int64)
    it = combinations(range(22), 8)
    while chunk := list(islice(it, 4096)):
        x = np.zeros((len(chunk), 22), dtype=np.uint8)
        x[np.arange(len(chunk))[:, None], np.array(chunk)] = 1
        for t, (b, lag) in enumerate(cases):
            code = (8*x[:, :1]+4*x[:, b:b+1]+2*x+np.roll(x, -lag, axis=1))
            hist[t] += np.bincount(code.ravel(), minlength=16)
    check(np.all(hist.sum(axis=1) == WORDS*22), "Must enumerate every origin")
    return hist.tolist()


def verify_pairs():
    p, q = choose(1), choose(2)
    s, d, i = [[F(n, den) for n in row]
               for row, den in ((SAME, DEN), (DISTINCT, DEN), (BROKEN, BASE))]
    for law, joint, target in ((s, p, d), (d, q, None), (i, p*p, i)):
        latent = [1-2*p+joint, p-joint, p-joint, joint]
        pairs = list(product(range(2), repeat=2))
        check([sum(w*cell(y, x) for w, x in zip(latent, pairs))/67**2
               for y in pairs] == law, "Pair model")
        if target:
            # Stochastic replacement of the second bit with hit rate
            # (4-y)/21. It degrades the healthy law and fixes independence.
            for j in (0, 2):
                a, b = law[j:j+2]
                check([(17*a+18*b)/21, (4*a+3*b)/21] == target[j:j+2], "Garbling")
    check(8*30+14*2 == 22*67*F(2, 11), "Uniform origin")
    return dict(same=SAME, distinct=DISTINCT, den=DEN, broken=BROKEN, base=BASE)


def census():
    outcomes = list(product(range(2), repeat=4))
    independent = [F(a*b, DEN**2) for a in DISTINCT for b in DISTINCT]
    p2, p3, p4 = map(choose, (2, 3, 4))
    for t, row in enumerate(counts()):
        observed = [F(sum(n*cell(y, x) for x, n in zip(outcomes, row)), 22*WORDS*67**4)
                    for y in outcomes]
        delta = [a-b for a, b in zip(observed, independent)]
        moment = (t*p2+(4-2*t)*p3+(18+t)*p4)/22
        gap = (t-F(2, 21))*(p2-2*p3+p4)/22
        check(moment == F(row[-1], 22*WORDS) == gap+p2*p2, "Fourth moment")
        excess = F(28, 67)**4 * gap
        check(delta == [(-1)**sum(y)*excess for y in outcomes], "Every fourth-order cell")
        check(all(delta[j]+delta[j^bit] == 0 for bit in (1, 2, 4, 8) for j in range(16)),
              "Every three-bit projection")
        yield dict(arcs=t, hidden_counts=row, moment=str(moment), excess=str(excess),
                   shared=list(map(str, observed)), independent=list(map(str, independent)),
                   variation=str(8*abs(excess)))


def run(write=False):
    record = dict(hashes=source_hashes(HOME, [*PINS, "origin_source.py", "four_bits.py"]),
                  words=WORDS, pair=verify_pairs(), cases=list(census()))
    seal("minimum.json", record, write)
    return record
