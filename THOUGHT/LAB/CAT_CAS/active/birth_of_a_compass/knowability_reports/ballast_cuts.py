"""After scoring, compress parallel lower bounds into disjunctive witnesses.

FRAME: calibration
OFF-FRAME: bounded observations of unknown additive actuators
CARRIER: catalytic_tape
REPRO: python3 -B audit_ballast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which safe experiments generate new safe experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
import sys

from ballast_check import ROOT,Audit


def minimal(dev,row,e):
    # Choose minimum total cardinality over chains constrained to earliest
    # levels. A group's permanent loss must block every member of the next.
    @lru_cache(maxsize=None)
    def closure(blocked):
        allowed = set(range(18))-set(blocked)
        span = dev.origin
        while True:
            ready = {j for j in allowed if dev.bits[j]&span}
            if not ready:
                return allowed
            for j in ready:
                span |= dev.add(span,j)
            allowed -= ready

    target = dev.t
    plans = {(target,):(1,[(target,)])}
    for k in reversed(range(1,row['target_round'])):
        layer = [j for j,r in enumerate(row['ranks']) if r==k]
        prev = {}
        for n in range(1,len(layer)+1):
            for group in combinations(layer,n):
                blocked = closure(group)
                opts = [(size+n,[group]+chain) for after,(size,chain) in plans.items()
                        if set(after)<=blocked]
                if opts:
                    prev[group] = min(opts)
        plans = prev
    total,chain = min(plans.values())
    # Check each cut with an independent fixed point over explicit vectors.
    # Signed-sum support is rebuilt from scratch at each sweep.
    vec = [tuple(x+y for x,y in zip(a,b)) for a,b in zip(e['offsets'],e['errors'])]
    for omit,later in zip(chain,chain[1:]):
        have = set()
        while True:
            support = {(0,)*dev.d}
            for j in have:
                support = support | {tuple(x+s*y for x,y in zip(v,vec[j]))
                                     for v in support for s in (-1,1)}
            pool = {j for j in range(18) if j not in omit and tuple(dev.a[j]) in support}
            if have==pool:
                break
            have = pool
        assert have.isdisjoint(later)

    # Recover an actual path in the live recipe DAG that contains a member
    # of each group in succession. Extra links between groups are allowed.
    paths = {}
    for p,_ in e['live']['log']:
        x = p[-1]-1
        k,path = max([(0,[])]+[paths[abs(i)-1] for i in p[:-1]])
        paths[x] = (k+int(x in chain[k]),path+[x])
    assert paths[target][0]==len(chain)
    return dict(job=row['job'],chain=chain,path=paths[target][1],size=total)


def main(mode):
    assert __debug__ and mode in ('record','check')
    events = list(map(json.loads,(ROOT/'ballast_stream.jsonl').read_text().splitlines()))
    records = json.loads((ROOT/'ballast_audit.json').read_bytes())
    audits = [minimal(Audit(e),r,e) for e,r in zip(events,records,strict=True) if r['chain']]
    print('widths',Counter(len(g) for a in audits for g in a['chain'][:-1]))
    print('at least one alternative',sum(a['size']>len(a['chain']) for a in audits))
    for a in audits:
        if len(a['chain'])==7:
            print(a)
    raw = (json.dumps(audits,sort_keys=True,separators=(',',':'))+'\n').encode()
    out = ROOT/'ballast_cuts.json'
    if mode=='record':
        with out.open('xb') as f:
            f.write(raw)
    assert out.read_bytes()==raw


if __name__=='__main__':
    main(sys.argv[1])
