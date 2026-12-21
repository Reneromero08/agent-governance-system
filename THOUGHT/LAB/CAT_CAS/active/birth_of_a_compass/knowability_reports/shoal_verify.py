"""Verify the whole-order deletion via independent integer inversion.

FRAME: readout
OFF-FRAME: counting hidden stations through path coincidences
CARRIER: catalytic_tape
REPRO: python3 -B audit_shoal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, operating on a learned geometry of possible measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
"""
import json
from collections import Counter
from itertools import combinations

from audit_shoal import ROOT
from shoal_global import recover
from shoal_check import census,truth,from_types,contacts
from shoal import masks


def invert(m,d,fixed):
    # Work in the opposite direction. Assign all intersections on subbanks
    # in numeric order. Every strict subset has a smaller numeric label.
    n = 1<<m
    y = [0]*n
    def fill(s):
        while s<n:
            if s&(s-1)==0:
                y[s] = d
                s += 1
                continue
            lo,hi = (fixed[s],fixed[s]) if s in fixed else (0,d)
            # Missing top intersection enters with alternating sign.
            for a in masks(s):
                rest = s^a
                if not rest:
                    continue
                c = y[a]
                v = (rest-1)&rest
                while v:
                    c += (-1 if v.bit_count()%2 else 1)*y[a|v]
                    v = (v-1)&rest
                if rest.bit_count()%2:
                    hi = min(hi,c)
                else:
                    lo = max(lo,-c)
                if lo>hi:
                    return
            if lo==hi:
                y[s] = lo
                s += 1
                continue
            for k in range(lo,hi+1):
                y[s] = k
                yield from fill(s+1)
            return
        yield tuple(y)
    return list(fill(1))


def main():
    assert __debug__
    for m in (3,4):
        actual = {tuple(sorted(truth(rows).items())) for rows in census(m,2)}
        found = {tuple(sorted(h.items())) for h in recover(m,2,{},Counter())}
        assert actual==found and len(invert(m,2,{}))==len(found)
        print('unconstrained',m,len(found))
    for k in range(2,6):
        d = 1<<(k-2)
        full = (1<<k)-1
        a = from_types(k,[s for s in masks(full) if s.bit_count()%2])
        fixed = {s:contacts(a,s) for s in range(1,full) if s.bit_count()>1}
        assert len(invert(k,d,fixed))==len(list(recover(k,d,fixed,Counter())))==2
    print('two alternatives each at orders 2 to 5')
    records = (ROOT/'shoal_stream.jsonl').read_text().splitlines()
    cases = json.loads((ROOT/'shoal_global.json').read_text())['cases']
    stats = Counter()
    for i,total,num,_,_,_ in cases:
        item = json.loads(records[i])
        d = item['d']
        fixed = {s:y for s,l,h,y,c in item['log'] if c and s.bit_count()<=3}
        solutions = invert(item['m'],d,fixed)
        assert len(solutions)==num==1
        assert all(solutions[0][s]==y for s,l,h,y,c in item['log'])
        stats.update(jobs=1,readings=total,launches=total*4*d**4)
    print(stats)


if __name__=='__main__':
    main()
