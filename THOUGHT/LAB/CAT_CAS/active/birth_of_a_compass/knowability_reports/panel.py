"""Target-blind calibration from partial square certificates.

FRAME: readout
OFF-FRAME: target-blind Boolean calibration and a withheld response
CARRIER: catalytic_tape
REPRO: python3 -B audit_panel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, necessity of feedback before the next job
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from functools import cache
from itertools import combinations


def pairs(n):
    return sorted((1<<i)|(1<<j) for i,j in combinations(range(n),2))


def square(x,p):
    a = p & -p
    x &= ~p
    return x,x+a,x+p-a,x+p


def paint(x,value):
    # An alternating square becomes a constant square.
    return value ^ (x.bit_count() & 1)


class Panel:
    def __init__(self,n):
        self.size = 1<<n
        self.faces = {p:[square(x,p) for x in range(self.size) if not x&p]
                      for p in pairs(n)}
        self.tests = 0
        self.views = 0

    def possible(self,seen):
        keep = []
        for p,faces in self.faces.items():
            for f in faces:
                self.tests += 1
                color = seen.get(f[0])
                if color is not None and all(seen.get(x)==color for x in f[1:]):
                    break
            else:
                keep.append(p)
        return keep

    def rival(self,seen):
        self.views += 1
        keep = self.possible(seen)
        if len(keep)>1:
            for p in keep:
                for f in self.faces[p]:
                    colors = {seen[x] for x in f if x in seen}
                    if len(colors)>1:
                        continue
                    for c in (0,1):
                        if colors and c not in colors:
                            continue
                        # Could this face go constant in a completion
                        # preserving a different tiling?
                        for q in keep:
                            if q==p:
                                continue
                            for base in sorted({x&~q for x in f}):
                                self.tests += 1
                                if all(x in f or seen.get(x)==c for x in square(base,q)):
                                    break
                            else:
                                x = next(i for i in f if i not in seen)
                                return keep,(x,p,q,f[0],c)
        return keep,None

    def acquire(self,read,order=None,fixed=False):
        seen,trace = {},[]
        while True:
            keep,rival = self.rival(seen)
            assert keep
            if rival is None:
                return keep,trace
            x = rival[0]
            if fixed:
                x = len(seen)
            elif order is not None:
                x = order(tuple(sorted(seen.items())))
            assert x not in seen
            value = read(x)
            seen[x] = paint(x,value)
            trace.append((x,value,rival))

    def solve(self,keep,job,hole):
        assert hole not in job and len(job)==self.size-1
        seen = {x:paint(x,v) for x,v in job.items()}
        return [v for v in (0,1)
                if set(keep).intersection(self.possible(seen | {hole:paint(hole,v)}))]


def planner(panel):
    # Count each feasible complete assignment once even with multiple pairs.
    @cache
    def mass(state):
        seen = dict(state)
        if len(seen)==panel.size:
            return int(bool(panel.possible(seen)))
        x = next(i for i in range(panel.size) if i not in seen)
        return sum(mass(child) for child in split(state,x))

    def split(state,x):
        return [tuple(sorted(state+((x,c),))) for c in (0,1)]

    @cache
    def optimum(state):
        count = mass(state)
        if not count or panel.rival(dict(state))[1] is None:
            return 0,None
        return min((count+sum(optimum(child)[0] for child in split(state,x)),x)
                   for x in range(panel.size) if x not in dict(state))

    value = optimum(())[0]
    return value,lambda state:optimum(state)[1],dict(nodes=optimum.cache_info().currsize,
                                                   masses=mass.cache_info().currsize)
