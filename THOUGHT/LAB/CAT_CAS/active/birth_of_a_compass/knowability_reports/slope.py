"""Discover signed implications, request access and compile the next test.

FRAME: readout
OFF-FRAME: binary switch settings and a unate residual alarm
CARRIER: catalytic_tape
REPRO: python3 -B audit_slope.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using acquired order to generate the next audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
"""
from collections import Counter
from functools import lru_cache


def points(bits):
    while bits:
        b = bits & -bits
        yield b.bit_length()-1
        bits ^= b


def cost(x):
    return x.bit_count(),x


@lru_cache(None)
def cube(n):
    top = (1<<(1<<n))-1
    lower = [top//((1<<(1<<i))+1) for i in range(n)]
    layer = [0]*(n+1)
    for x in range(1<<n):
        layer[x.bit_count()] |= 1<<x
    return top,lower,layer


def close(n,yes,no,inc,dec,work):
    """Bit x describes one switch setting. Incomparable axes stay frozen."""
    _,lower,_ = cube(n)
    for _ in range(n+1):
        work['rounds'] += 1
        for i in points(inc|dec):
            h,m = 1<<i,lower[i]
            if h&inc:
                yes |= (yes&m)<<h
                no |= (no>>h)&m
            else:
                no |= (no&m)<<h
                yes |= (yes>>h)&m
        if yes&no or inc&dec:
            raise ValueError('conflicting implications')
        old = inc|dec
        for i,m in enumerate(lower):
            h = 1<<i
            if no&m&(yes>>h):
                inc |= h
            if yes&m&(no>>h):
                dec |= h
        if inc&dec:
            raise ValueError('conflicting directions')
        if old==inc|dec:
            return yes,no,inc,dec
    raise AssertionError('closure cap')


def edge(yes,no,i,lower):
    h = 1<<i
    diff = lower[i]&((yes&(no>>h))|(no&(yes>>h)))
    x = min(points(diff),key=cost)
    return x,x+h


def compile_audit(n,yes,inc,dec,work):
    top,lower,_ = cube(n)
    no = top^yes
    core = top
    for i in points(inc|dec):
        h,m = 1<<i,lower[i]
        if inc&h:
            core &= ~(((yes&m)<<h)|((no>>h)&m))
        else:
            core &= ~(((no&m)<<h)|((yes>>h)&m))
    keep = core
    extra = []
    for _ in range(n+1):
        y,z,a,b = close(n,yes&keep,no&keep,0,0,work)
        if y|z==top:
            assert y==yes
            break
        i = next(points((inc|dec)&~(a|b)))
        u,v = edge(yes,no,i,lower)
        keep |= (1<<u)|(1<<v)
        extra.append([i,u,v])
    else:
        raise AssertionError('edge cap')
    return dict(core=hex(core),extra=extra,
                audit=[[x,(yes>>x)&1] for x in sorted(points(keep),key=cost)])


def learn(n,read,previous=None,prior=(),plan=True):
    top,_,layers = cube(n)
    work = Counter()
    paid,rises = [],[]
    yes = no = inc = dec = peak = 0
    mismatch = None
    for x,value in prior:
        if value:
            yes |= 1<<x
        else:
            no |= 1<<x
        peak = max(peak,x.bit_count())
    if previous:
        for x,want in previous['audit']:
            y = read(x)
            paid.append([x,y])
            peak = max(peak,x.bit_count())
            if y:
                yes |= 1<<x
            else:
                no |= 1<<x
            work['review'] += 1
            if y!=want:
                mismatch = x
                break
    while True:
        yes,no,inc,dec = close(n,yes,no,inc,dec,work)
        unknown = top^(yes|no)
        if not unknown:
            break
        width = next(k for k,row in enumerate(layers) if row&unknown)
        x = next(points(layers[width]&unknown))
        if width>peak:
            free = ((1<<n)-1)^(inc|dec)
            # Orient each unresolved axis with x minimal, then maximal.
            rises.append([len(paid),x,inc|(free&~x),inc|(free&x)])
            peak = width
        y = read(x)
        paid.append([x,y])
        if y:
            yes |= 1<<x
        else:
            no |= 1<<x
    result = dict(paid=paid,rises=rises,peak=peak,inc=inc,dec=dec,
                  truth=hex(yes),mismatch=mismatch)
    if plan:
        result.update(compile_audit(n,yes,inc,dec,work))
    result['work'] = dict(work)
    return result
