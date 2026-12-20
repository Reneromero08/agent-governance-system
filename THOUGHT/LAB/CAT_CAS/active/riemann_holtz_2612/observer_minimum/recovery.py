"""Minimum predictive state and the price of carrying the original along.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B recovery.py
"""
from collections import deque
from itertools import combinations_with_replacement, product
from math import comb
from random import Random

from run import classes


def label(keys):
    ids = {}
    return tuple(ids.setdefault(key, len(ids)) for key in keys)


class Machine:
    """Finite deterministic observer. Every input state is allowed initially."""

    def __init__(self, readings, actions):
        n = len(readings)
        if not n or any(len(a) != n or any(not 0 <= x < n for x in a) for a in actions):
            raise ValueError("require total actions on a nonempty set")
        codes = label(readings)
        while True:
            refined = label((codes[x], *(codes[a[x]] for a in actions)) for x in range(n))
            if refined == codes:
                break
            codes = refined
        buckets = [[] for _ in range(max(codes)+1)]
        pairs = []
        for x,c in enumerate(codes):
            pairs.append((c,len(buckets[c])))
            buckets[c].append(x)
        self.encode = tuple(pairs)
        self.decode = tuple(map(tuple,buckets))
        self.output = tuple(readings[b[0]] for b in buckets)
        self.ops = tuple(tuple(codes[a[b[0]]] for b in buckets) for a in actions)

    def step(self, code, instruction):
        return self.ops[instruction][code]

    def trace(self, code, word):
        yield self.output[code]
        for op in word:
            code = self.step(code,op)
            yield self.output[code]


def distinguish(readings, actions, x, y):
    """Independent shortest separating suffix on raw states, or None."""
    queue = deque([(x,y,())])
    seen = {(x,y)}
    while queue:
        u,v,path = queue.popleft()
        if readings[u] != readings[v]:
            return path
        for j,a in enumerate(actions):
            pair = a[u],a[v]
            if pair not in seen:
                seen.add(pair)
                queue.append((*pair,path+(j,)))
    return None


def finite_check():
    cases = pairs = 0
    maps = list(product(range(3),repeat=3))
    for output in product(range(2),repeat=3):
        for actions in product(maps,repeat=2):
            machine = Machine(output,actions)
            for i in range(3):
                c,r = machine.encode[i]
                assert machine.decode[c][r] == i and machine.output[c]==output[i]
                for j,a in enumerate(actions):
                    assert machine.step(c,j)==machine.encode[a[i]][0]
                    if len(set(a))==3:
                        assert len(set(machine.ops[j]))==len(machine.output)
                for k in range(i):
                    w = distinguish(output,actions,i,k)
                    other = machine.encode[k][0]
                    assert (w is None)==(c==other)
                    if w is not None:
                        assert list(machine.trace(c,w))[-1]!=list(machine.trace(other,w))[-1]
                    pairs += 1
            cases += 1
    print("finite machines, unordered pairs", cases, pairs)


class Clock:
    """Rank directly into the predictive state count. Public m and N."""

    def __init__(self,m,n):
        self.m,self.n = m,n
        # F(0,t) allows just the empty vector when t is even.
        row = [1-t%2 for t in range(n+1)]
        for _ in range(m):
            prev = 1
            for t in range(1,n+1):
                old = row[t]
                row[t] += prev+row[t-1]
                prev = old
        self.top = tuple(row)
        self.states = row[n]
        assert self.states==classes(m,n)

    def convert(self, *, code=None, vector=None):
        """Enumerate coordinates in order 0,+1,-1,+2,-2,..."""
        writing = vector is not None
        if writing:
            if (len(vector)!=self.m or sum(map(abs,vector))>self.n or
                    (self.n-sum(vector))%2):
                raise ValueError("impossible differences")
            code = 0
        elif not 0 <= code < self.states:
            raise ValueError("invalid state")
        t = self.n
        row = list(self.top)
        decoded = []
        for i in range(self.m):
            # Invert the generating-series multiplier (1+z)/(1-z).
            prev = 1
            for j in range(1,t+1):
                old = row[j]
                row[j] -= prev+row[j-1]
                prev = old
            for k in range(2*t+1):
                a = (k+1)//2
                x = a if k%2 else -a
                size = row[t-a]
                if (x==vector[i] if writing else code<size):
                    decoded.append(x)
                    t -= a
                    break
                code += size if writing else -size
            else:
                raise AssertionError("empty suffix")
        if writing:
            return code
        assert code==0 and t%2==0
        return tuple(decoded)

    def split(self,h):
        if len(h)!=2*self.m or min(h)<0 or sum(h)!=self.n:
            raise ValueError("invalid histogram")
        d = tuple(x-y for x,y in zip(h,h[self.m:]))
        hidden = [min(x,y) for x,y in zip(h,h[self.m:])]
        # Rank weak compositions by the positions of their separators.
        rank = pos = 0
        for i,x in enumerate(hidden[:-1],1):
            pos += x
            rank += comb(pos,i)
            pos += 1
        return self.convert(vector=d),rank

    def recover(self,c,rank):
        d = self.convert(code=c)
        extra = (self.n-sum(map(abs,d)))//2
        end = extra+self.m-1
        if not 0 <= rank < comb(end,self.m-1):
            raise ValueError("invalid residual")
        positions = [end]
        for i in range(self.m-1,0,-1):
            x = positions[-1]-1
            while comb(x,i)>rank:
                x -= 1
            rank -= comb(x,i)
            positions.append(x)
        cuts = [-1]+positions[::-1]
        hidden = [y-x-1 for x,y in zip(cuts,cuts[1:])]
        return tuple(z+max(0,sign*x) for sign in (1,-1) for x,z in zip(d,hidden))

    def move(self,c,direction):
        d = self.convert(code=c)
        if direction==1:
            nxt = d[1:]+(-d[0],)
        elif direction==-1:
            nxt = (-d[-1],)+d[:-1]
        else:
            raise ValueError("one step only")
        return self.convert(vector=nxt),(self.n+sum(nxt))//2


def clock_check():
    total = 0
    for m in range(1,6):
        for n in range(7):
            clock = Clock(m,n)
            counts = [0]*clock.states
            for xs in combinations_with_replacement(range(2*m),n):
                h = tuple(xs.count(i) for i in range(2*m))
                c,r = clock.split(h)
                counts[c] += 1
                assert clock.recover(c,r)==h
                for sign in (-1,1):
                    u,answer = clock.move(c,sign)
                    assert answer==sum((x-sign)%(2*m)<m for x in xs)
                    assert clock.move(u,-sign)[0]==c
                total += 1
            assert min(counts)>0 and max(counts)==comb(n//2+m-1,m-1)
    print("histograms",total)
    rng = Random(582679)
    for m in (32,512):
        n = 4*m
        clock = Clock(m,n)
        max_fiber = comb(n//2+m-1,m-1)
        print("slots, histogram bits, predictive bits, residual bits",2*m,
              (comb(n+2*m-1,n)-1).bit_length(),(clock.states-1).bit_length(),
              (max_fiber-1).bit_length())
        random_h = [0]*(2*m)
        for _ in range(n):
            random_h[rng.randrange(2*m)] += 1
        for h in (tuple(random_h), (2,)*(2*m),
                  (0,)*(m-1)+(n//2,)+(0,)*(m-1)+(n//2,),
                  (n,)+(0,)*(2*m-1)):
            c,r = clock.split(h)
            assert clock.recover(c,r)==h
            after,y = clock.move(c,1)
            assert y==sum(h[1:m+1])
            before,y = clock.move(after,-1)
            assert before==c and y==sum(h[:m]) and clock.recover(before,r)==h
        for c in (0,clock.states-1,rng.randrange(clock.states)):
            assert clock.convert(vector=clock.convert(code=c))==c


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    finite_check()
    clock_check()
