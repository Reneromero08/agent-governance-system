"""Use local experimental contrasts as letters of a question.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_prism.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of multi-outcome measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software meters with explicit prices, no hardware claim
"""
from collections import Counter
from weave import canonical

CLOCKS = (2, 4, 6, 8)
PRICE = 32


def pack(x, length, instructions):
    slots = [[] for _ in range(length)]
    for y, mask in instructions:
        for t in mask:
            slots[t].append(y)
    return tuple(v for s in slots for v in [x] + s)


def discover(base, read):
    x, y, z = base
    assert x == z and y != x
    # Roles are defined by the pair lesson. No multiway mask or rank hints.
    code, log = {}, []
    for length in CLOCKS:
        mask = ()
        code[length] = [(mask, 0, 0)]
        used = {0}
        while True:
            for tick in range(length):
                if tick in mask:
                    continue
                child = tuple(sorted(mask + (tick,)))
                word = pack(x, length, [(y, child)])
                free = read(False, word)
                bound = read(True, word)
                delta = bound - free
                log.append((length, mask, child, free, bound, delta not in used))
                if delta not in used:
                    code[length].append((child, free, delta))
                    used.add(delta)
                    mask = child
                    break
            else:
                break
    return code, log


def analytic():
    return {h: [(tuple(range(k)), k%2, 2*k) for k in range(h+1)] for h in CLOCKS}


def partitions(n, count, ceiling):
    if count == 1:
        if 0 < n <= ceiling:
            yield (n,)
        return
    for a in range((n+count-1)//count, min(n-count+1,ceiling)+1):
        for tail in partitions(n-a, count-1, a):
            yield (a,) + tail


class Planner:
    def __init__(self, code, depth=8, balanced=False):
        self.code = code
        self.depth = depth
        self.balanced = balanced
        self.totals = [0, 0]
        self.plans = {}
        self.work = Counter()

    def plan(self, n):
        while n >= len(self.totals):
            m = len(self.totals)
            best = None
            for b in range(2, min(m, self.depth+1)+1):
                available = [h for h, words in self.code.items() if len(words) >= b]
                if not available:
                    continue
                # Each level adds one more occurrence. Shorter clocks dominate.
                h = min(available)
                if self.balanced:
                    sizes = [tuple((m+b-1-i)//b for i in range(b))]
                else:
                    sizes = partitions(m, b, m)
                weights = [len(mask) for mask,_,_ in self.code[h][:b]]
                for allocation in sizes:
                    self.work['partitions'] += 1
                    self.work['terms'] += b
                    pulses = h + sum(k*a for k,a in zip(weights,allocation))
                    if pulses > 193:
                        continue
                    total = m*(PRICE+2*pulses) + sum(self.totals[a] for a in allocation)
                    proposal = total, h, allocation
                    if best is None or proposal < best:
                        best = proposal
            assert best
            self.totals.append(best[0])
            self.plans[m] = best[1:]
        return self.plans[n]

    def infer(self, n, read, usage):
        reps, result = [], []
        for x in range(n):
            options = [None] + reps
            while len(options) > 1:
                length, sizes = self.plan(len(options))
                usage[len(sizes)] += 1
                choices, steps = {}, []
                offset = neutral = 0
                for j, size in enumerate(sizes):
                    mask, free, delta = self.code[length][j]
                    group = options[offset:offset+size]
                    offset += size
                    choices[delta] = group
                    for y in group:
                        if y is None:
                            assert not mask
                        else:
                            steps.append((y,mask))
                            neutral += free
                word = pack(x,length,steps)
                options = choices[read(word)-neutral]
            r = options[0]
            if r is None:
                reps.append(x)
                r = x
            result.append(r)
        return canonical(result)
