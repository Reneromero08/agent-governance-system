"""A complete retrospective search over sets of sensing edges, with resets.

FRAME: readout
OFF-FRAME: aggregate acquisition for bounded binary prediction
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B marquetry_bound.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize observations whose absence excludes every common optimal decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived bits and anonymous aggregate access in software
"""
from functools import cache
from itertools import combinations
from math import lcm
import sys
from time import monotonic,process_time

from audit_marquetry import ROOT,open_record,pack,seal,digest,KIND
from marquetry import PATH,TRI,LOW,FIXED,COVER,choose,moments,options,minimum

PIN = '89ee39e98db16e24c566d72640e43ec3d62c341b393f68397bb6f2dbb6654231'
EDGES = list(combinations(range(8),2))
BATCH = {q:sum(1<<EDGES.index(tuple(sorted((q[0],a)))) for a in q[1:]) for q in COVER}
HIT = {t:sum(1<<i for i,(u,v) in enumerate(EDGES) if t>>u&1 and t>>v&1) for t in TRI}
assert all({t for t,m in HIT.items() if m&v}==COVER[q] for q,v in BATCH.items())
ALL = (1<<28)-1


def bits(mask):
    while mask:
        b = mask & -mask
        yield b
        mask ^= b


def requirements(total,prior,full):
    # With all other moments disclosed, the true minimum at a path is best[s].
    # Each missing triple can reduce that lower bound by a known amount.
    start,_ = options(total,prior)
    exact,_ = options(total,full)
    best = {s:min(v[0] for v in row.values()) for s,row in exact.items()}
    optimum,_ = minimum(best)
    discounts,needed = {},{}
    for s,row in start.items():
        discounts[s] = [(0,0)]
        need = 0
        for j,prices in row.items():
            if j!=-1 and min(prices)<best[s]:
                discounts[s].append((HIT[s[0]|1<<j],best[s]-min(prices)))
            if exact[s][j][0]==best[s] and len(prices)>1:
                need |= HIT[s[0]|1<<j]
        if any(len(v)==1 and v[0]==best[s] for v in row.values()):
            need = 0
        needed[s] = need
    clauses = set()
    possible = set()
    for seq in PATH.values():
        margin = sum(best[s] for s in seq)-optimum
        if margin==0:
            possible.add(tuple(sorted({needed[s] for s in seq if needed[s]})))
        groups = [discounts[s] for s in seq]
        if sum(max(a for _,a in g) for g in groups)<=margin:
            continue
        scale = lcm(margin.denominator,*(a.denominator for g in groups for _,a in g))
        ints = [[(e,int(v*scale)) for e,v in g] for g in groups]
        def threats(i,left,mask):
            if left<0:
                clauses.add(mask)
            elif i<len(ints):
                for e,v in ints[i]:
                    threats(i+1,left-v,mask|e)
        threats(0,int(margin*scale),0)
    minimal = []
    for clause in sorted(clauses,key=lambda m:(m.bit_count(),m)):
        if not any(c&clause==c for c in minimal):
            minimal.append(clause)
    assert possible and all(minimal)
    return optimum,minimal,sorted(possible)


def oracle(total,prior,full,limit=2000000):
    optimum,clauses,winners = requirements(total,prior,full)
    def check(path):
        table = prior.copy()
        for q in path:
            table.update({t:full[t] for t in COVER[q]})
        decision = choose(total,table,'coverage')[2]
        assert decision and decision['price']==str(optimum)
    check(FIXED)
    # Cover remaining selected edges with any two-edge scans. A scan may
    # contain an unselected second edge. Extra disclosure is monotone.
    @cache
    def pack_edges(edges,k):
        if edges==0:
            return ()
        if edges.bit_count()>2*k:
            return None
        first = edges&-edges
        for q,mask in BATCH.items():
            if first&mask:
                tail = pack_edges(edges&~mask,k-1)
                if tail is not None:
                    return (q,)+tail
        return None
    seen = set()
    def visit(edges):
        if edges in seen:
            return None
        if len(seen)>=limit:
            raise OverflowError
        seen.add(edges)
        if edges.bit_count()>10:
            return None
        need = next((c for c in clauses if not c&edges),0)
        if not need:
            for choices in winners:
                test = next((c for c in choices if not c&edges),0)
                if not test:
                    # If unpackable, no extension can fit either.
                    return pack_edges(edges,5)
                need |= test
        if edges.bit_count()==10:
            return None
        for bit in bits(need):
            result = visit(edges|bit)
            if result is not None:
                return result
        return None
    try:
        schedule = visit(0)
        if schedule is not None:
            check(schedule)
        outcome = 'six' if schedule is None else 'shortcut'
    except OverflowError:
        schedule,outcome = None,'unresolved'
    return dict(price=str(optimum),mandatory=sum(c.bit_count()==3 for c in clauses),
                clauses=len(clauses),winners=len(winners),visited=len(seen),
                packed=pack_edges.cache_info().currsize,schedule=schedule,status=outcome)


def main(mode):
    assert __debug__ and mode in ('check','record')
    start = monotonic()
    assert digest((ROOT/'MARQUETRY_BOUND.md').read_bytes())=='09832240f8115d243c958d274fab4dcc011a06768b2e2863f868ba1c28619dd2'
    data = open_record((ROOT/'marquetry.holo').read_bytes(),PIN,KIND)
    healthy = oracle(moments([1]*256),{m:0 for m in LOW},{m:0 for m in LOW+TRI})
    assert healthy['schedule']==()
    results = dict(packet=PIN,constant=healthy)
    for k in ('marquetry-code','marquetry-prose'):
        rows = []
        for i,p in enumerate(data[k]):
            prior = {int(m):v for m,v in p['initial'].items()}
            full = prior.copy()
            for t in p['arms']['fixed']['trace']:
                for m,v in t['reply'].items():
                    assert full.setdefault(int(m),v)==v
            assert set(full)==set(LOW+TRI)
            proof = oracle(moments(p['inventory']),prior,full)
            assert proof['price']==p['arms']['live']['decision']['price']
            rows.append(proof)
            print(k,i,*(proof[a] for a in ('mandatory','clauses','visited','status')),flush=True)
        results[k] = rows
    seal('marquetry_bound.json',pack(results)+b'\n',mode=='record')
    print('wall',monotonic()-start,'CPU',process_time())


if __name__=='__main__':
    main(sys.argv[1])
