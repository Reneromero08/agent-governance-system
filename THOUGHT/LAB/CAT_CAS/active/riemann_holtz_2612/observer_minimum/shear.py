"""Exact future equivalence for reversible nonlinear phase updates.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B shear.py
"""
from collections import Counter
from itertools import combinations_with_replacement, product
from random import Random


class Observer:
    def __init__(self, k, a, d, n):
        assert k >= 2 and 0 <= a < k and 0 <= d <= k and n >= 5 and n % 2
        self.k, self.a, self.d, self.n = k, a, d, n
        self.m = 1 << k
        self.r = k - a
        self.s = max(0, self.r - d - 1)
        self.bits = k + self.r + max(0, self.s - 1)

    def encode(self, x, q, y):
        # Both q and y have the same low bit. All higher unused bits drop.
        high = (y % (1 << self.s)) >> 1
        return x % self.m | ((q % (1 << self.r)) << self.k) | (high << (self.k+self.r))

    def decode(self, state):
        x = state % self.m
        q = (state >> self.k) % (1 << self.r)
        y = ((state >> (self.k+self.r)) << 1) | (q & 1)
        return x, q, y

    def step(self, state, cmd):
        x, q, y = self.decode(state)
        u, v, b = cmd
        h = v << self.d
        x += (u << self.a)*q + self.n*b
        q += h*(2*y+self.n*h)
        return self.encode(x, q, y+self.n*h)

    def observe(self, state):
        return (state >> (self.k-1)) & 1

    def moments(self, sums, cmd):
        # Direct uncompressed running totals, reduced after each update.
        x, q, y = sums
        u, v, b = cmd
        h = v << self.d
        return ((x+(u << self.a)*q+self.n*b) % self.m,
                (q+h*(2*y+self.n*h)) % self.m, (y+self.n*h) % self.m)

    def two_words(self, pair, cmd):
        # Direct recurrence when only parity of the linear term can matter.
        assert self.s <= 1
        x, q = pair
        u, v, b = cmd
        x = (x + ((u*q) << self.a) + self.n*b) % self.m
        if self.d >= self.r:
            return x, q
        if self.d+1 < self.r:
            q += (v & q & 1) << (self.r-1)
        if 2*self.d < self.r:
            q += (self.n*v*v) << (2*self.d)
        return x, q % (1 << self.r)

    def witness(self, state):
        x, q, y = self.decode(state)
        # Lift q modulo successive powers of two while holding the sum.
        odds = q % 4 or 4
        ys = [1]*odds + [0]*(self.n-odds)
        ys[-1] += y-odds
        for j in range(1, self.r-1):
            if (sum(t*t for t in ys)-q) & (1 << (j+1)):
                ys[0] += 1 << j
                ys[-1] -= 1 << j
        return [x]+[0]*(self.n-1), [t % self.m for t in ys]


def aggregate(xs, ys):
    return sum(xs), sum(t*t for t in ys), sum(ys)


def literal(model, xs, ys, cmd):
    u, v, b = cmd
    for i, y in enumerate(ys):
        xs[i] = (xs[i]+(u << model.a)*y*y+b) % model.m
        ys[i] = (y+(v << model.d)) % model.m


def refine(model):
    # Independent automaton: x-total and entire unordered y-panel.
    # Only the MSB of x-total is initially observable.
    m = model.m
    states = list(product(range(m), combinations_with_replacement(range(m), model.n)))
    index = {v:i for i,v in enumerate(states)}
    edges = [(index[((x+model.n)%m,ys)],
              index[((x+(sum(y*y for y in ys)<<model.a))%m,ys)],
              index[(x,tuple(sorted((y+(1<<model.d))%m for y in ys)))])
             for x,ys in states]
    colors = [int(x >= m//2) for x,_ in states]
    while True:
        ids = {}
        new = []
        for i, links in enumerate(edges):
            key = (colors[i], *(colors[j] for j in links))
            new.append(ids.setdefault(key,len(ids)))
        if len(ids)==len(set(colors)):
            break
        colors = new
    mapping = {}
    for (x,ys), col in zip(states,new):
        code = model.encode(*aggregate([x],ys))
        assert mapping.setdefault(code,col)==col
    assert len(mapping)==len(set(mapping.values()))==len(ids)==1 << model.bits
    return len(states)


def check():
    totals = Counter()
    for k in (2,3):
        for a in range(k):
            for d in range(k+1):
                model = Observer(k,a,d,5)
                totals["refined states"] += refine(model)
                totals["machines"] += 1
                for z in range(1 << model.bits):
                    assert model.encode(*aggregate(*model.witness(z))) == z
                    if model.s <= 1:
                        for cmd in product(range(model.m),repeat=3):
                            assert model.two_words(model.decode(z)[:2],cmd)==model.decode(model.step(z,cmd))[:2]
                            totals["two-word edges"] += 1
                    totals["codes"] += 1
    rng = Random(719839)
    for k in (4,8,16,32,64):
        for n in (5,31,257):
            for a,d in ((0,0),(0,k-2),(k//2,k//2),(k-1,0),(1,1)):
                model = Observer(k,a,d,n)
                initial = rng.getrandbits(model.bits)
                xs,ys = model.witness(initial)
                # Randomize the representative, retaining the aggregate x.
                for i in range(1,n):
                    xs[i] = rng.randrange(model.m)
                    xs[0] = (xs[0]-xs[i]) % model.m
                origin = xs[:], ys[:]
                state = initial
                sums = tuple(v % model.m for v in aggregate(xs,ys))
                pair = sums[0], sums[1] % (1 << model.r)
                assert model.encode(*sums)==initial
                words = [tuple(rng.randrange(model.m) for _ in range(3)) for _ in range(64)]
                undo = [c for u,v,b in reversed(words) for c in [(0,-v,0),(-u,0,-b)]]
                for cmd in words+undo:
                    literal(model,xs,ys,cmd)
                    if model.s <= 1:
                        pair = model.two_words(pair,cmd)
                        assert pair==(sum(xs)%model.m,sum(y*y for y in ys)%(1 << model.r))
                        totals["two-word steps"] += 1
                    state = model.step(state,cmd)
                    sums = model.moments(sums,cmd)
                    assert sums==tuple(v % model.m for v in aggregate(xs,ys))
                    assert model.encode(*sums)==state
                    assert model.observe(state)==int(sum(xs)%model.m >= model.m//2)
                    totals["stream steps"] += 1
                assert (xs,ys)==origin and state==initial
                totals["round trips"] += 1
    # Dropping a permitted distinction: y=1 versus y=-1.
    for d in (0,30):
        model = Observer(32,0,d,5)
        xs = [0]*5
        ya, yb = [1,0,0,0,0], [model.m-1,0,0,0,0]
        states = [model.encode(*aggregate(xs,y)) for y in (ya,yb)]
        assert (states[0]==states[1]) == (d==30)
        for cmd in [(0,1,0),(1,0,0)]:
            states = [model.step(z,cmd) for z in states]
        # Difference in X can be exposed by a common rotation.
        b = -model.decode(states[0])[0]*pow(5,-1,model.m) % model.m
        bits = [model.observe(model.step(z,(0,0,b))) for z in states]
        assert bits == ([0,1] if d==0 else [0,0])
    print(dict(totals))
    for a,d in [(0,0),(0,30),(16,16),(31,0)]:
        model = Observer(32,a,d,5)
        print("a,d",a,d,"bits",model.bits,"32-bit words",(model.bits+31)//32)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    check()
