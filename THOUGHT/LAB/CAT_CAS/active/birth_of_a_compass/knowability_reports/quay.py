"""Synthesize integer launches from an affine family of possible meters.

FRAME: readout
OFF-FRAME: reconstructing an unknown linear response before irreversible interference
CARRIER: catalytic_tape
REPRO: python3 -B audit_quay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving future experimental access from paid responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact rational software instrument, no hardware claim
"""
from fractions import Fraction as Q
from math import gcd,lcm


def axes(n):
    return [[int(i==j) for j in range(n)] for i in range(n)]


def primitive(row):
    scale = lcm(*(Q(x).denominator for x in row))
    ints = [int(scale*x) for x in row]
    g = gcd(*ints)
    if not g:
        return ints
    if next(z for z in ints if z)<0:
        g = -g
    return [z//g for z in ints]


def tensor(v,y):
    return [a*b for a in v for b in y]


def total(rows):
    return list(map(sum,zip(*rows,strict=True)))


class Space:
    def __init__(self,archive=()):
        self.reductions = 0
        self.rows = {}
        for row in archive:
            j = next(i for i,v in enumerate(row) if v)
            assert j not in self.rows
            self.rows[j] = row

    def reduce(self,v):
        v = list(v)
        for j,r in self.rows.items():
            if v[j]:
                self.reductions += 1
                a = Q(v[j],r[j])
                v = [b-a*c if c else b for b,c in zip(v,r,strict=True)]
        return v

    def add(self,v):
        r = primitive(self.reduce(v))
        if any(r):
            j = next(i for i,b in enumerate(r) if b)
            self.rows[j] = r

    def ask(self,v,y,read):
        query = tensor(v,y)
        r = self.reduce(query+[0])
        if any(r[:-1]):
            ans = read(v)
            self.add(query+[-ans])
            return ans
        return int(r[-1])


def kernel(basis,residuals):
    # Eliminate by column, carrying the original integer recipe along.
    seen = {}
    result = []
    width = len(residuals[0])
    for v,r in zip(basis,residuals,strict=True):
        row = primitive(r+v)
        for j,p in seen.items():
            if row[j]:
                row = primitive([a*p[j]-b*row[j] for a,b in zip(row,p,strict=True)])
        if any(row[:width]):
            seen[next(i for i,x in enumerate(row) if x)] = row
        else:
            result.append(primitive(row[width:]))
    return result


def safe(space,basis,signals):
    return kernel(basis,[sum((space.reduce(tensor(v,y)+[0]) for y in signals),[])
                          for v in basis])


def recover(commands,replies):
    # Map columns in the launch basis back to the external coordinates.
    n = len(commands)
    s = Space()
    for u,y in zip(commands,replies,strict=True):
        s.add(u+y)
    return [s.reduce(v+[0]*n)[n:] for v in axes(n)]


def solve(commands,replies):
    # A primitive-normalized row stores [u, y]. Residual is -M v.
    return [[str(-x) for x in col] for col in recover(commands,replies)]


def control(columns,target):
    n = len(target)
    solver = Space()
    for col,u in zip(columns,axes(n),strict=True):
        solver.add(list(map(Q,col))+u)
    answer = solver.reduce(target+[0]*n)
    assert not any(answer[:n])
    return [str(-x) for x in answer[n:]]


def discover(n,archive,launch,read,mode):
    evidence = Space(archive)
    commands,replies,log = [],[],[]
    basis = axes(n)
    status = 'solved'
    for k in range(n):
        v = basis[0]
        answer = launch(v)
        if answer is None:
            status = 'collision'
            break
        commands.append(v)
        replies.append(answer)
        if k+1==n:
            break
        signal = total(replies)
        route = []
        log.append(route)
        if mode=='direct':
            basis = kernel(basis,[[read(w)] for w in basis])
            route.append(len(basis))
            continue
        if mode=='interpolate':
            values = [[evidence.ask(w,signal,read)] for w in basis]
            basis = kernel(basis,values)
            route.append(len(basis))
            continue
        greedy = mode=='greedy'
        if greedy:
            basis = axes(n)
        while True:
            viable = safe(evidence,basis,replies if greedy else [signal])
            route.append(len(viable))
            if len(viable)>=(1 if greedy else n-k-1):
                basis = viable
                break
            probe = next((w for w in basis if any(
                evidence.reduce(tensor(w,signal)+[0])[:-1])),None)
            if probe is None:
                status = 'refused'
                break
            evidence.ask(probe,signal,read)
        if status!='solved':
            break
    model = solve(commands,replies) if status=='solved' else None
    return dict(status=status,model=model,geometry=log,
                reductions=evidence.reductions),list(evidence.rows.values())
