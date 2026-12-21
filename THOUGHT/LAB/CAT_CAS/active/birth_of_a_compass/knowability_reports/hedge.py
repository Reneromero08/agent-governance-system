"""Reusable version elimination, contingent protocols and their arithmetic compiler.

FRAME: readout
OFF-FRAME: choosing a lower-cost policy after single-use deployments
CARRIER: catalytic_tape
REPRO: python3 -B audit_hedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which trials can settle counterfactual credit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from functools import cache
from itertools import combinations,product
from hedge_oracle import Game,invoice,masks


def regions(code,lo,hi,free):
    return sum(x for i,x in enumerate((lo,hi,free)) if code>>i&1)


def finish(code,admit,lo,hi,free):
    a,b,f = code
    x = int(admit(regions(a,lo,hi,free)))
    y = int(admit(regions(b,lo,hi,free)))
    return bool(f>>(2*x+y)&1)


def raw_fit():
    reveal = [a for a in range(2) if all(invoice(b,a,-1)==invoice(b,a,1)
                                         for b in range(2))]
    assert len(reveal)==1
    arm = reveal[0]
    cond = [(a,b,t) for a,b in combinations(range(8),2) for t in range(16)]
    decisions = []
    count = 0
    trajectory = []
    for n in range(1,4):
        game = Game(n)
        for family in range(1,game.ones+1):
            decisions.append((n,family,game.depth(family)))
            for c in masks(game.full):
                for p in masks(c):
                    truth = game.terminal(family,c,p,arm)
                    lookup = [family>>regions(i,c^p,p,game.full^c)&1 for i in range(8)]
                    cond = [(a,b,t) for a,b,t in cond
                            if (t>>(2*lookup[a]+lookup[b])&1)==truth]
                    count += 1
        trajectory.append(len(cond))
    assert cond
    quantifiers = list(product(range(2),repeat=2))
    for n,family,expected in decisions:
        quantifiers = [q for q in quantifiers if
                       generic(n,family,cond[0],q)[0]==expected]
    assert quantifiers
    return dict(arm=arm,gate=cond[0],loop=quantifiers[0]),dict(
        labels=count,fleets=len(decisions),sizes=trajectory,gates=cond,loops=quantifiers)


def generic(n,family,gate,loop):
    outer,inner = [any if q else all for q in loop]
    full = (1<<n)-1
    def admit(x):
        return bool(family>>x&1)

    @cache
    def win(c,p,r):
        if not r:
            return finish(gate,admit,c^p,p,full^c)
        return outer(good(c,p,b,r) for b in masks(full^c))

    def good(c,p,b,r):
        return inner(win(c|b,p|x,r-1) for x in masks(b))

    depth = next((r for r in range(1,n+1) if win(0,0,r)),None)
    @cache
    def choose(c,p,r):
        return next(b for b in masks(full^c) if good(c,p,b,r))
    return depth,choose,win


def symmetric(gate,loop):
    # Quotient by arbitrary site permutations. lo and hi bound total high count.
    outer,inner = [any if q else all for q in loop]
    @cache
    def win(n,lo,hi,hole,r):
        if not r:
            return finish(gate,lambda x:x!=hole,n-hi,lo,hi-lo)
        return outer(good(n,lo,hi,hole,k,r) for k in range(hi-lo+1))

    def good(n,lo,hi,hole,k,r):
        return inner(win(n,lo+i,hi-k+i,hole,r-1) for i in range(k+1))

    def solve(n,lo,hi,hole):
        for r in range(1,hi-lo+1):
            if win(n,lo,hi,hole,r):
                return r,next(k for k in reversed(range(hi-lo+1))
                              if good(n,lo,hi,hole,k,r))
        raise AssertionError('unresolved symmetric case')
    return solve


def arithmetic(op,x,y):
    if op==0:
        return min(x,y)
    if op==1:
        return max(x,y)
    return x+y if op==2 else x-y


def evaluate(program,lo,hi,hole):
    op,a,b = program
    values = (lo,hi,hole,0,1)
    def leaf(key):
        j,i,k = key
        return arithmetic(j,values[i],values[k])
    return arithmetic(op,leaf(a),leaf(b))


def compiler(code):
    lesson = symmetric(code['gate'],code['loop'])
    # 0+x includes all primitive leaves. Canonical order by syntax.
    leaves = sorted(set([(2,3,i) for i in range(5)]+
                        [(2,i,j) for i in range(5) for j in range(i,5)]+
                        [(3,i,j) for i in range(5) for j in range(5)]))
    programs = list(product(range(4),leaves,leaves))
    options = [programs[:],programs[:]]
    changes = []
    labels = 0
    for n in range(2,9):
        for lo,hole,hi in combinations(range(n+1),3):
            wanted = lesson(n,lo,hi,hole)
            for i,price in enumerate(wanted):
                options[i] = [p for p in options[i] if evaluate(p,lo,hi,hole)==price]
            labels += 1
        changes.append([n,*map(len,options)])
    assert all(options)
    return [o[0] for o in options],dict(syntax=len(programs),counts=changes,
                                       survivors=options,labels=labels)


def schedule(n,hole,policy):
    lo,hi = 0,n
    while lo<hole<hi:
        r,k = [evaluate(p,lo,hi,hole) for p in policy]
        assert 1<=k<hi-lo and r>0
        count = yield (k,hi-lo-k if r==1 else 0)
        if r==1:
            return
        lo,hi = lo+count,hi-k+count
    yield (0,hi-lo)
