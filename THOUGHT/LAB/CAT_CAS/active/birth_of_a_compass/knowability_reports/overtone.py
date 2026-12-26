"""Infer a shared subprogram, then fit the dynamics of its prediction errors.

FRAME: readout
OFF-FRAME: numerical spectral returns on CatOS and EigenBuddy
CARRIER: software_orbit
REPRO: bash overtone.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an internal operation between unfinished searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: investigator supplies grammar and scalar readout, no hardware claim
"""
from itertools import product, combinations_with_replacement
from math import isfinite

ALPHABET = (1,-1,2,-2,0,3)  # integer shifts, negate, square
CALL = 4


def apply(word,x,fragment=()):
    for c in word:
        if c == CALL:
            x = apply(fragment,x)
        elif c == 3:
            x *= x
        elif not c:
            x = -x
        else:
            x += c
    return x


def close(x,y,eps=1e-8):
    return isfinite(x) and abs(x-y)<=eps*(1+abs(y))


def programs(limit, fragment):
    for n in range(1,limit+1):
        yield from product(ALPHABET+((CALL,) if fragment else ()),repeat=n)


def first_exact(rows,limit,fragment,log):
    for prog in programs(limit,fragment):
        log['evaluations'] += 1
        if all(close(apply(prog,x,fragment),y) for x,y in rows):
            return prog
    return None


def induce(left,right):
    log = dict(evaluations=0, proposals=[])
    answer = first_exact(left,4,(),log)
    if not answer:
        raise RuntimeError('source not representable')
    candidates = list(dict.fromkeys(answer[i:i+n] for n in range(1,len(answer)+1)
                                    for i in range(len(answer)+1-n)))
    rank = []
    for part in candidates:
        codes = [first_exact(s,3,part,log) for s in (left,right)]
        cost = None
        if all(codes):
            cost = len(part)+sum(map(len,codes))
            rank.append((cost,len(part),len(log['proposals']),part))
        log['proposals'].append(dict(part=part,codes=codes,cost=cost))
    return dict(log,first=answer,selected=min(rank)[-1] if rank else answer)


def period(word):
    for i in range(1,len(word)+1):
        if word[:i]*(len(word)//i)==word:
            return word[:i]


def feature(factors, op, x, e):
    vals = (1.,x,e,apply(op,x),apply(op,e))
    y = 1.
    for i in factors:
        y *= vals[i]
    return y


def feedback(op, rows):
    samples = [(x,y-apply(op,x),z-apply(op,y)) for x,y,z in rows]
    count = 0
    for size in range(1,4):
        for factors in combinations_with_replacement(range(5),size):
            count += 1
            col = [feature(factors,op,x,e) for x,e,_ in samples]
            norm = sum(v*v for v in col)
            if norm == 0:
                continue
            k = sum(v*w[2] for v,w in zip(col,samples))/norm
            if abs(k-round(k))<1e-7:
                k = round(k)
            if all(close(k*v,w[2]) for v,w in zip(col,samples)):
                return dict(op=op, correction=[k,factors],searched=count)
    return dict(op=op, correction=None,searched=count)


def forecast(model, x, y, fixed=None):
    op,rule = model['op'],model['correction']
    e = y-apply(op,x)
    path,naive = [x,y],[x,y]
    for _ in range(3):
        e = rule[0]*feature(rule[1],op,path[-2],e) if rule else 0.
        path.append(apply(op,path[-1])+e)
        naive.append(apply(op,naive[-1]))
    probe = fixed or max([2,3],key=lambda j:abs(path[j]-naive[j]))
    return probe,path[probe],path[4]
