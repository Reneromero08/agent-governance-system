"""Independent guard completion in coordinates with one bit removed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_contrast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, universal control from incomplete experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from itertools import combinations
from functools import lru_cache, reduce
from operator import xor

import numpy as np

from audit_switchyard import act, longest, reach
from switchyard import WORD


def points(n):
    return [0] + [1 << i for i in range(n)] + [
        (1 << i) + (1 << j) for i in range(n) for j in range(i)]


@lru_cache(maxsize=None)
def features(n):
    terms = points(n)
    return [sum(2 << j for j, m in enumerate(terms) if m & x == m)
            for x in range(1 << n)]


def span(vectors, target):
    piv = {}
    for v in vectors:
        while v:
            pos = v & -v
            if pos not in piv:
                piv[pos] = v
                break
            v ^= piv[pos]
    while target:
        low = target & -target
        if low not in piv:
            return False
        target ^= piv[low]
    return True


class Check:
    def __init__(self, n, observations, dirs):
        self.masks = points(len(dirs))
        self.columns = {}
        self.v = next((v for x, v in observations if v), None)
        if self.v is None:
            return
        v = self.v
        bit = v & -v
        feat = features(n-1)
        def f(x):
            y = x ^ v if x & bit else x
            return feat[(y & (bit-1)) | ((y >> 1) & -bit)]
        # Full reduction on the quotient. The lowest bit encodes the known value.
        piv = {}
        for x, d in observations:
            assert d in (0, v)
            z = f(x) | int(d != 0)
            for b, r in piv.items():
                if z & b:
                    z ^= r
            assert z != 1
            if z:
                b = (z & -2) & -(z & -2)
                for j, r in piv.items():
                    if r & b:
                        piv[j] ^= z
                piv[b] = z
        self.free = len(points(n-1))-len(piv)
        @lru_cache(maxsize=None)
        def label(x):
            z = f(x)
            for b, row in piv.items():
                if z & b:
                    z ^= row
            return z
        for x, d in observations:
            assert label(x) == int(bool(d))
        width = len(points(n-1))+1
        tests = points(n)
        self.target = sum(1 << (width*j) for j in range(len(tests)))
        for m in self.masks:
            t = reduce(xor, (a for j, a in enumerate(dirs) if m >> j & 1), 0)
            self.columns[m] = sum(label(x ^ t) << (width*j) for j, x in enumerate(tests))
        if self.free:
            x = next(x for x in tests if label(x) > 1)
            freebit = (label(x) & -2) & -(label(x) & -2)
            one = [label(u) & 1 for u in tests]
            two = [a ^ int(bool(label(u) & freebit)) for u, a in zip(tests, one)]
            assert one != two
            self.witness = dict(x=x, first=one, second=two)
        label.cache_clear()

    def possible(self, omit=None):
        if self.v is None:
            return False
        return span((col for m, col in self.columns.items()
                     if omit is None or not (m >> omit & 1)), self.target)


def validate(log, table):
    states = np.arange(len(table[0]))
    cols = np.array(table, dtype=np.intp)
    cover = {0}
    for item in log:
        d, w = item['delta'], item['word']
        assert d not in cover and 0 < len(w) <= WORD
        cover |= {x ^ d for x in cover}
        assert (act(cols, w, states) == (states ^ d)).all()
    return len(cover)


def audit(learner, table):
    n = len(table)
    cols, states = np.array(table), np.arange(1 << n)
    banned = [reach(table, i)[1] for i in range(n)]
    proof, physical, strict, erased, evidence = [], [], [], [], []
    witness = None
    count = 0
    for j, item in enumerate(learner.log):
        p = item['p']
        event = [(x, d, parents) for _, q, x, d, parents in learner.events[:item['cut']] if p == q]
        earlier = learner.dirs[:j]
        test = Check(n, [(x, d) for x, d, _ in event], earlier)
        assert test.v == item['delta'] and test.possible()
        assert reduce(xor, (test.columns[m] for m in item['shifts']), 0) == test.target
        assert test.free == len(points(n))-item['rank']
        if test.free and not witness:
            witness = dict(p=p, **test.witness)
        stripped = Check(n, [(x, d) for x, d, via in event if not via], earlier)
        evidence.append((test.free, stripped.possible()))
        for k, parent in enumerate(learner.ids[:j]):
            if p not in banned[parent]:
                physical.append((parent, p))
            if test.possible(omit=k):
                continue
            cut = [q for q in item['word'] if q != parent]
            if (act(cols, cut, states) == (states ^ item['delta'])).all():
                continue
            proof.append((parent, p))
            # Remove direct uses of the shift. Keep even indirect evidence
            # acquired via a different earlier controller.
            without = [(x, d) for x, d, via in event if parent not in via]
            again = Check(n, without, earlier)
            count += 1
            if not again.possible():
                erased.append((parent, p))
                if p not in banned[parent]:
                    strict.append((parent, p))
    ids = learner.ids
    return dict(proof=proof, physical=physical, erased=erased, strict=strict,
                paths={name: longest(ids, edges) for name, edges in (
                    ('word', proof), ('measurement', erased), ('physical', physical), ('both', strict))},
                evidence=evidence, witness=witness, erase_checks=count,
                reach=len(reach(table)[0]), coverage=validate(learner.log, table))
