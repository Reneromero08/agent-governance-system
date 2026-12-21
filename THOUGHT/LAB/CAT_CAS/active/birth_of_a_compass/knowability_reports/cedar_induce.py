"""Infer the two universal programs from simulated truth tables only.

FRAME: readout
OFF-FRAME: prediction on anonymous monotone switch services
CARRIER: catalytic_tape
REPRO: python3 -B audit_cedar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, a learned experiment that generates its own successors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from functools import cache
from itertools import product


def bits(mask):
    while mask:
        x = mask & -mask
        yield x
        mask -= x


@cache
def formulas(n,mask):
    if mask.bit_count()==1:
        return {sum(1<<x for x in range(1<<n) if x&mask):mask}
    found = {}
    left = (mask-1)&mask
    while left:
        right = mask-left
        if left<right:
            for a,p in formulas(n,left).items():
                for b,q in formulas(n,right).items():
                    found[a&b] = ['and',p,q]
                    found[a|b] = ['or',p,q]
        left = (left-1)&mask
    return found


def worlds(n):
    return {k:v for mask in range(1,1<<n) for k,v in formulas(n,mask).items()}


def response(tab,x):
    return tab>>x&1


def mins(tab,mask):
    x = mask
    result = []
    while x:
        if response(tab,x) and all(not response(tab,x-i) for i in bits(x)):
            result.append(x)
        x = (x-1)&mask
    return result


def parts(tab,mask):
    groups = []
    for m in mins(tab,mask):
        u = m
        for v in groups[:]:
            if u&v:
                u |= v
                groups.remove(v)
        groups.append(u)
    return [(u,min(mins(tab,u))) for u in groups]


def question(m,i,a,b):
    return (i if a else 0) | (m-i if b else 0)


def fold(code,table,pairs):
    v = [table>>(2*x+y)&1 for x,y in pairs]
    return int(all(v)) if code==0 else int(any(v)) if code==1 else sum(v)%2


def experiment(which,z,scope,witness):
    return (0,witness,scope,z^scope,z)[which]


def calibrate():
    data = []
    for n in range(1,5):
        u = (1<<n)-1
        for t in worlds(n):
            m = u
            for i in bits(u):
                if response(t,m-i):
                    m -= i
            data.append((u,t,m))
    size = sum(u+1 for u,_,_ in data)
    def fit(minimal):
        policies = list(product(range(2),range(2),range(3),range(16)))
        for u,t,original in data:
            m = original if minimal else u
            for x in range(u+1):
                local = {(a,b):[(int(bool(x&i)),response(t,(x&~m)|question(m,i,a,b)))
                                  for i in bits(m)] for a,b in product(range(2),repeat=2)}
                policies = [(a,b,code,table) for a,b,code,table in policies
                            if fold(code,table,local[a,b])==response(t,x)]
        return policies
    first = fit(True)
    wide = fit(False)
    assert len(first)==1 and not wide
    a,b,_,_ = first[0]
    candidates = list(product(range(5),range(256)))
    cases = 0
    for u,t,m in data:
        z = u-m
        residual = {i:sum(response(t,question(m,i,a,b)|w)<<w for w in range(u+1))
                    for i in bits(m)}
        for i in bits(m):
            for scope,witness in parts(residual[i],z):
                for j,other in residual.items():
                    if j==i:
                        continue
                    seen = [response(other,experiment(k,z,scope,witness)) for k in range(5)]
                    for w in range(u+1):
                        if w&m:
                            continue
                        cases += 1
                        c = response(residual[i],w&scope)
                        r = response(other,w&~scope)
                        actual = response(other,w)
                        candidates = [(k,h) for k,h in candidates
                                      if (h>>(4*seen[k]+2*c+r))&1==actual]
    assert candidates and len({h for k,h in candidates})==1
    assert all(k in (1,2) for k,h in candidates)
    return dict(worlds=len(data),truth_bits=size,sharing_cases=cases,
                role=first[0],reuse=candidates[0],equivalents=candidates)
