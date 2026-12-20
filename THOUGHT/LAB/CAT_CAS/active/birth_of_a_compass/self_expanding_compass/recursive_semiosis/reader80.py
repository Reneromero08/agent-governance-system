"""Search inside learned equivalence classes and localize a contradiction.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run80.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, challenge exclusions and locate counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from functools import reduce
from operator import or_
import reader79 as r
import direct79


def path(a,b):
    out = [a]
    while a!=b:
        a ^= (a^b)&-(a^b)
        out.append(a)
    return out


def propose(seen,pool,limit):
    unions = [reduce(or_,ms) for ms in r.learn(list(seen.items()))]
    legal = seen.keys() | set(pool)
    def evaluate(x):
        claims = {}
        score = 0
        for a in sorted(seen):
            bits = a^x
            d = bits.bit_count()
            if d>limit or not all(v in legal for v in path(a,x)):
                continue
            for j,u in enumerate(unions):
                if bits&u or (j in claims and claims[j][0]<=d):
                    continue
                claims[j] = (d,a,seen[a][j],u)
        score = sum(c[0] for c in claims.values())
        return score,x,sorted((j,*c) for j,c in claims.items())
    return max(map(evaluate,pool),key=lambda e:e[0])


def experiment(initial,available,read,arm):
    seen = dict(initial)
    pool = list(available)
    log = []
    def buy(x,claims):
        pool.remove(x)
        event = dict(x=x,claims=claims)
        log.append(event)
        seen[x] = read(x)
        event["reply"] = seen[x]
        return event

    while len(log)<4:
        rows = list(seen.items())
        if arm in ("ambiguity","coverage","random"):
            x = (direct79.ask(rows,pool) if arm=="ambiguity" else
                 r.acquire(rows,pool) if arm=="coverage" else pool[0])
            buy(x,[])
            continue
        limit = 1 if arm=="flip" else 1<<(3-len(log))
        _,x,claims = propose(seen,pool,limit)
        event = buy(x,claims)
        broken = [c for c in claims if c[3]!=seen[x][c[0]]]
        if not broken or arm!="local":
            continue
        j,d,a,_,u = broken[0]
        chain = path(a,x)
        lo,hi = 0,d
        while hi-lo>1:
            mid = (lo+hi)//2
            y = chain[mid]
            if y not in seen:
                buy(y,[])["midpoint"] = True
            if seen[y][j]==seen[chain[lo]][j]:
                lo = mid
            else:
                hi = mid
        event["witness"] = [j,chain[lo],chain[hi]]
    return log
