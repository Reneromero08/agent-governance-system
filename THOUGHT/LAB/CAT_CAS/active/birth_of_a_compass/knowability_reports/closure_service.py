"""Offer stock pilots and equality of anonymous population histograms.

FRAME: readout
OFF-FRAME: matching anonymous populations on a finite dispatcher
CARRIER: catalytic_tape
REPRO: python3 -B audit_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing self-generated distinctions across anonymous protocols
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from itertools import combinations, product

from closure import FULL, PAIRS, STATES, bind, populations
from recursive_service import Rack, Interface, carry

PARTITIONS = [s for s in product(range(4), repeat=4) if s[0] == 0 and
              all(s[k] <= 1 + max(s[:k]) for k in range(1, 4))]
assert len(PARTITIONS) == 15
WORK = [({i: 1}, {j: 1}) for i, j in PAIRS] + [
    populations([(-1)**((i & mask).bit_count()) for i in STATES])
    for mask in range(1, 16)]
SUBSETS = [w for n in range(1, 5) for w in combinations(FULL, n)]


def device(kind, seed, j, slot):
    rack = Rack(kind, seed, j, slot)
    s = PARTITIONS[j % len(PARTITIONS)]
    rack.bank = [rack.bank[s.index(k)] for k in s]
    return rack


def partition(rack, bound, w):
    power = Counter(w)
    sums = [0]*16
    for i in FULL:
        sign, addr = bound[i]
        for x in STATES:
            bit = (x >> i) & int(addr == rack.secret[i])
            sums[x] += rack.value(i, sign*power[i], bit)
    return [sums.index(v) for v in sums]


def split(labels, pair):
    diff = Counter()
    for x, n in pair[0].items():
        diff[labels[x]] += n
    for x, n in pair[1].items():
        diff[labels[x]] -= n
    return any(diff.values())


class Bench:
    def __init__(self, rack, parent, rename=False, source=False):
        self.eye = Interface(rack, 'rename' if rename else 'live')
        self.rename = rename
        self.source = source
        self.bound = bind(parent, self.eye.read)
        self.tables = {}
        self.trace = []
        p = len(self.eye.calls)
        self.bill = Counter(calls=p, pilots=p, members=8*p, raw_letters=6*p,
                            source_queries=p if source else 0, tape_failures=0, added=0)

    def table(self, w):
        if w not in self.tables:
            self.tables[w] = partition(self.eye.rack, self.bound, w) if self.bound else [0]*16
        return self.tables[w]

    def ask(self, w, pair):
        assert self.bound and 1 <= len(w) <= 4
        same = not split(self.table(w), pair)
        tags = (48, 217) if self.rename else (9, 73)
        a, b = tags[0], tags[0 if same else 1]
        refs = [a, b]
        target = refs[::-1] if self.eye.rack.flip else refs
        labels = carry(bytes((refs[::-1] if self.rename else refs) + target))
        ans = None if labels[0] == labels[1] else labels[:2].index(labels[2]) ^ int(self.rename)
        assert ans is None or ans == self.eye.rack.flip
        self.bill['calls'] += 1
        self.bill['source_queries'] += int(self.source)
        self.bill['members'] += 2*sum(sum(m.values()) for m in pair)
        self.bill['raw_letters'] += 6*len(w)
        if self.source:
            self.trace.append(''.join(map(str, w)) + ('?' if ans is None else str(ans)))
        return ans

    def play(self, words):
        stops = []
        for pair in WORK:
            if self.bound:
                for k, w in enumerate(words, 1):
                    answer = self.ask(w, pair)
                    if answer is not None:
                        stops.append([k, answer])
                        break
                else:
                    stops.append([0, None])
            else:
                stops.append([0, None])
        return dict(p=self.eye.calls, stops=stops, bill=self.bill)
