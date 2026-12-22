"""Compile one-bit measurement trees using primitive response capacities.

FRAME: readout
OFF-FRAME: one-bit access to a persistent anonymous Lab map
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_facet.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, autonomous measurement synthesis from failed separation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software readout with a persistent route and exact replies
"""
from functools import lru_cache
from time import process_time


ARMS = ('live', 'balance', 'economy', 'coherent', 'inherited')


def binary(n):
    if n <= 1:
        return 0
    d = (n-1).bit_length()
    return (d+1)*n-(1 << d)


@lru_cache(None)
def lower(n, limit):
    if n <= 1 or n <= 2*limit:
        return binary(n)
    assert limit
    return n+min(lower(i, limit)+lower(n-i, limit) for i in range(1, limit+1))


class Compass:
    def __init__(self, pulses, start):
        self.start = start
        self.size = len(pulses)
        self.full = (1 << self.size)-1
        self.atoms = tuple(sum((1 << r) for r, trace in enumerate(pulses) if trace[j] == 1 << i)
                           for j in range(11) for i in range(11))
        self.table = []
        # The only joins use one receiver. An entry is a union of one
        # earlier measurement and one more illuminated input.
        for j in range(11):
            rules = {1 << i: self.atoms[11*j+i] for i in range(11)}
            for length in range(1, 5):
                for mask, answer in sorted(rules.items()):
                    if mask.bit_count() != length:
                        continue
                    self.table.append((j, mask, answer))
                    if length < 4:
                        for i in range(mask.bit_length(), 11):
                            rules[mask | (1 << i)] = answer | rules[1 << i]
        self.table.sort(key=lambda t: (t[1].bit_count(), t[0], t[1]))
        assert len(self.table) == 6171
        self.by_receiver = [[t for t in self.table if t[0] == j] for j in range(11)]

    def train(self, mode):
        stats = dict(calls=0, activations=0, height=0, examined=0, cuts=0, profiles=0)

        @lru_cache(50000)
        def capacity(ids):
            stats['profiles'] += 1
            n = ids.bit_count()
            return max((v for atom in self.atoms if (v := (atom & ids).bit_count()) < n),
                       default=0)

        def branch(ids, level):
            if process_time()-self.start >= 600:
                raise RuntimeError('measurement budget reached')
            n = ids.bit_count()
            if n == 1:
                stats['height'] = max(stats['height'], level)
                return list(pulses_local[ids.bit_length()-1])
            assert 1 < n <= self.size and level < self.size
            table = self.table
            if mode == 'coherent':
                table = next(group for j, group in enumerate(self.by_receiver)
                             if any(0 < (ids & a) < ids for a in self.atoms[11*j:11*j+11]))
            stats['examined'] += len(table)
            seen = set()
            best = None
            cap = 4*capacity(ids) if mode == 'inherited' else None
            for j, mask, raw in table:
                yes = ids & raw
                no = ids ^ yes
                if not yes or not no or yes in seen:
                    continue
                seen.update((yes, no))
                a = yes.bit_count()
                b = n-a
                k = mask.bit_count()
                diff = max(a, b)
                if mode == 'live':
                    floor = lower(a, 4*capacity(yes))+lower(b, 4*capacity(no))
                    score = floor, diff, k, j, mask
                elif mode == 'inherited':
                    score = lower(a, cap)+lower(b, cap), diff, k, j, mask
                elif mode == 'economy':
                    score = binary(a)+binary(b), k, diff, j, mask
                else:
                    assert mode in ('coherent', 'balance')
                    score = diff, k, j, mask
                if best is None or score < best:
                    best = score
                    selected = (j, mask, yes, no)
            stats['cuts'] += len(seen)//2
            j, mask, yes, no = selected
            stats['calls'] += n
            stats['activations'] += n*mask.bit_count()
            return [j, mask, branch(yes, level+1), branch(no, level+1)]

        pulses_local = [tuple(1 << next(i for i in range(11) if self.atoms[11*j+i] >> r & 1)
                              for j in range(11)) for r in range(self.size)]
        tree = branch(self.full, 0)
        capacity.cache_clear()
        return tree, stats
