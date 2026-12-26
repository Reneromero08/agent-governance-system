"""Hidden reversible actions, indistinguishable navigation controls and phase sensing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 blind reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from random import Random


def check(ok, message):
    if not ok:
        raise ValueError(message)


def paired(x, d):
    # Sign -1 is a set bit. Opposite corners give the same list of XORs.
    return tuple(((x >> i) ^ (x >> j)) & 1 for i, j in combinations(range(d), 2))


def fold(x, d):
    return min(x, x ^ ((1 << d)-1))


def edge(x, y):
    return min(x,y), max(x,y)


def step(x, direction, d, switches):
    y = x ^ (1 << direction)
    k = edge(fold(x,d), fold(y,d))
    return y ^ ((1 << d)-1) if k in switches else y


def base_edges(d):
    return sorted({edge(fold(x,d),fold(x ^ (1 << i),d))
                   for x in range(1 << d) for i in range(d)})


def navigation(d, switches):
    return {x: {step(x,i,d,switches) for i in range(d)} for x in range(1 << d)}


def walk(start, directions, d, switches):
    x = start
    path = [x]
    for i in directions:
        y = step(x,i,d,switches)
        check(step(y,i,d,switches) == x, "Move is not reversible")
        path.append(y)
        x = y
    return path


def gate(x, side=None):
    control = (x >> 1) & 1
    active = side is None or (control ^ ((x >> 2) & 1)) == side
    return x ^ control if active else x


def signed(d, rng):
    order = rng.sample(range(d), d)
    flips = rng.randrange(1 << d)
    return tuple(flips ^ sum(((x >> k) & 1) << i for i,k in enumerate(order))
                 for x in range(1 << d))


def operations(d, rng):
    options = [("G", tuple(gate(x) for x in range(1 << d)))]
    options.extend(("partial", tuple(gate(x,s) for x in range(1 << d))) for s in (0,1))
    options.extend(("legacy", signed(d, rng)) for _ in range(5))
    rng.shuffle(options)
    return options


class Tape:
    """One dirty phase cell and one meter for each simultaneous pair reading."""
    def __init__(self, d, code):
        self.d, self.code = d, code
        self.pre, self.post = sha256(), sha256()
        self.calls = self.disturbed = 0
        self.cache = {}
        self.counts = Counter()

    def read(self, x, op, category):
        self.counts[category] += 1
        key = x,op
        if key in self.cache:
            return self.cache[key]
        # op is a permutation table. Run it on the state byte and apply
        # its inverse only after undoing all phase operations.
        width = self.d*(self.d-1)//2
        outcomes = set()
        for dirty in range(4):
            t = bytearray([x]+[dirty]*width+[1]*width)
            before = bytes(t)
            t[0] = op[t[0]]
            signs = [1-2*b for b in paired(t[0], self.d)]
            for i,s in enumerate(signs,1):
                j = i+width
                t[j] = (t[j]+t[i]) % 4
                t[i] = (t[i]+s) % 4
                t[j] = (t[j]-t[i]) % 4
            self.disturbed += int(all(y != dirty for y in t[1:width+1]))
            check(set(t[width+1:]) <= {0,2}, "Invalid phase reading")
            outcomes.add(tuple(y//2 for y in t[width+1:]))
            for i in range(width,0,-1):
                j = i+width
                t[j] = (t[j]+t[i]) % 4
                t[i] = (t[i]-signs[i-1]) % 4
                t[j] = (t[j]-t[i]) % 4
            t[0] = op.index(t[0])
            check(bytes(t) == before, "Tape restoration failed")
            self.pre.update(before)
            self.post.update(t)
            self.calls += 1
        check(len(outcomes) == 1, "Dirty phase leaked")
        self.cache[key] = self.code[outcomes.pop()]
        return self.cache[key]

    def receipt(self):
        check(self.calls == self.disturbed == 4*len(self.cache) and
              self.pre.digest() == self.post.digest(), "Tape audit failed")
        return dict(logical=dict(self.counts), phase_trials=self.calls,
                    pre=self.pre.hexdigest(), post=self.post.hexdigest())


class World:
    def __init__(self, d, seed, bank=None):
        self.d = d
        rng = Random(seed)
        self.states = tuple(range(1 << d))
        self.options = operations(d, rng)
        self.gold = next(i for i,(k,_) in enumerate(self.options) if k == "G")
        values = sorted({paired(x,d) for x in self.states})
        self.tape = Tape(d, dict(zip(values, rng.sample(range(1 << 48),len(values)), strict=True)))
        self.bank = tuple(rng.choices(self.states,k=64)) if bank is None else bank
        self.start = rng.choice(self.states)
        self.directions = tuple(rng.choices(range(d),k=2048))

    def before(self, path, category):
        return tuple(self.tape.read(x,self.states,category) for x in path)

    def after(self, path, k, category):
        return tuple(self.tape.read(x,self.options[k][1],category) for x in path)

    def columns(self, path, category):
        return tuple(self.after(path,k,category) for k in range(len(self.options)))

    def path(self, switches):
        return walk(self.start,self.directions,self.d,switches)
