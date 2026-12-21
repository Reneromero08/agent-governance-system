"""Independent post-run audit of the maximum amount of transferable evidence.

FRAME: readout
OFF-FRAME: exact recovery of joint populations from anonymous counters
CARRIER: catalytic_tape
REPRO: python3 -B audit_chime.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating higher order measurements from shared constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software observations, no hardware claim
"""
from fractions import Fraction
from itertools import combinations
import json
import sys

from audit_vantage import ROOT,digest,pack
from audit_graft import seal
from chime_check import two

PIN = 'f08dd8fe3b2a7990438b7a118d9d3ba88079231efcf1ba4f05fdb70a0a768671'


def reduce_rows(equations):
    rows = {}
    for line in equations:
        v = list(map(Fraction,line))
        for j,row in sorted(rows.items()):
            if v[j]:
                v = [a-v[j]*b for a,b in zip(v,row)]
        i = next((k for k,x in enumerate(v[:-1]) if x),None)
        if i is None:
            if v[-1]:
                return None
            continue
        pivot = [x/v[i] for x in v]
        for j,row in list(rows.items()):
            if row[i]:
                rows[j] = [a-row[i]*b for a,b in zip(row,pivot)]
        rows[i] = pivot
    return rows


def vertices(f,g):
    # Each column pair induces 4-bin probabilities in two possible worlds.
    # Impose equal responses for every pair of truth masks, plus unit masses.
    lines = [[1]*4+[0]*4+[1],[0]*4+[1]*4+[1]]
    for left,right in two(f,g):
        lines.append([(left>>i)&1 for i in range(4)]+
                     [-((right>>i)&1) for i in range(4)]+[0])
    rows = reduce_rows(lines)
    if rows is None:
        return set()
    result = set()
    for zero in combinations(range(8),8-len(rows)):
        extra = [[int(j==i) for j in range(9)] for i in zero]
        forced = reduce_rows(list(rows.values())+extra)
        if forced is None or len(forced)!=8:
            continue
        v = tuple(forced[j][-1] for j in range(8))
        if min(v)>=0:
            assert all(sum(a*b for a,b in zip(v,line))==line[-1] for line in lines)
            result.add(v)
    return result


def run(record):
    data = (ROOT/'chime_stream.json').read_bytes()
    assert digest(data)==PIN
    pages = json.loads(data)['pages']
    tables = []
    ignored = {0,3,5,10,12,15}
    for f in range(16):
        if f in ignored:
            continue
        for g in range(16):
            if f==g:
                continue
            vs = vertices(f,g)
            possible = {i for i in range(4) if any(v[i] for v in vs)}
            # The true left gate depends on both arguments. A competitor
            # can fit only if the two left columns are identical.
            assert possible<={0,3},(f,g,possible)
            if len(possible)==2:
                assert f in (8,14)
            tables.append([f,g,[[str(x) for x in v] for v in sorted(vs)]])
    print('ordered pairs',len(tables),'vertices',sum(len(t[-1]) for t in tables))
    print('mix possible',[(f,g) for f,g,vs in tables
          if all(any(Fraction(v[j]) for v in vs) for j in (0,3))])
    for i,r in enumerate(pages):
        f = r['gate']
        n = len(r['population'])
        d = r['width']
        totals = [sum(x>>j&1 for x in r['population']) for j in range(d)]
        uncertain = sum(0<x<n for x in totals)>1
        def unequal(p):
            return any(x not in (0,(1<<p['width'])-1) for x in p['population'])
        def unique(prefix):
            if not uncertain:
                return True
            if f in ignored:
                return False
            return f not in (8,14) or unequal(r) or any(unequal(p) for p in prefix
                                                        if p['handle']==r['handle'])
        assert bool(r['supports'])==unique(pages[:i])
        assert (len(r['final'])==1)==unique(pages)
        assert all(len(k)<=1 for k in r['supports']+r['all_supports'])
    seal('chime_limit.json',pack(tables)+b'\n',record)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('record','check')
    run(sys.argv[1]=='record')
