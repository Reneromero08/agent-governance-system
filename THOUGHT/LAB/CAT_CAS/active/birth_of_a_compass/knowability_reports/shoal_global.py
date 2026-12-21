"""Post-run diagnostic: delete a whole order while keeping the original learner frozen.

FRAME: readout
OFF-FRAME: counting hidden stations through path coincidences
CARRIER: catalytic_tape
REPRO: python3 -B shoal_global.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, operating on a learned geometry of possible measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
"""
from collections import Counter
from itertools import combinations
from time import process_time
import sys
import json

from audit_shoal import ROOT,pack,GOALS
from audit_graft import seal



def recover(m,d,fixed,cost):
    # Extend a histogram on ports 0..i-1 by assigning the new port to
    # some of the existing endpoints, plus any remaining private ones.
    def step(i,h):
        cost['prefixes'] += 1
        if i==m:
            yield h
            return
        b = 1<<i
        names = [s^b for s in fixed if b<=s<2*b]
        need = [fixed[b|s] for s in names]
        atoms = sorted(h,key=lambda z:(-z.bit_count(),z))
        hits = [[j for j,s in enumerate(names) if x&s==s] for x in atoms]
        spare = [sum(n for x,n in h.items() if x&s==s) for s in names]
        extension = {}
        def assign(j,free):
            cost['search'] += 1
            if j==len(atoms):
                if not any(need):
                    yield from step(i+1,extension|({b:free} if free else {}))
                return
            x = atoms[j]
            n = h[x]
            for a in hits[j]:
                spare[a] -= n
            lower = max([0]+[need[a]-spare[a] for a in hits[j]])
            upper = min([n,free]+[need[a] for a in hits[j]])
            for take in range(lower,upper+1):
                for a in hits[j]:
                    need[a] -= take
                if take:
                    extension[x|b] = take
                if take<n:
                    extension[x] = n-take
                if all(0<=v<=free-take for v in need):
                    yield from assign(j+1,free-take)
                extension.pop(x,None)
                extension.pop(x|b,None)
                for a in hits[j]:
                    need[a] += take
            for a in hits[j]:
                spare[a] += n
        yield from assign(0,d)
    yield from step(0,{})


def main(mode):
    assert __debug__ and mode in ('record','check')
    t = process_time()
    cost = Counter()
    cases = []
    for i,line in enumerate((ROOT/'shoal_stream.jsonl').read_text().splitlines()):
        item = json.loads(line)
        paid = {s:y for s,l,h,y,c in item['log'] if c}
        high = {s:y for s,y in paid.items() if s.bit_count()>=4}
        if not high:
            continue
        fixed = {s:y for s,y in paid.items() if s not in high}
        m,d = item['m'],item['d']
        target = GOALS[item['goal']]
        worlds = list(recover(m,d,fixed,cost))
        alternatives = []
        original = False
        for world in worlds:
            count = lambda s:sum(v for x,v in world.items() if x&s==s)
            assert all(count(1<<j)==d for j in range(m))
            assert all(count(s)==v for s,v in fixed.items())
            delta = [s for s,v in high.items() if count(s)!=v]
            if sum(v*target(x) for x,v in world.items())!=item['answer']:
                assert delta
                alternatives.append(delta)
            elif not delta:
                original = True
        assert original
        # Smallest subset of the original high readings separating every
        # different answer. This is a transcript certificate, not a policy.
        seen = next(list(keep) for n in range(len(high)+1)
                    for keep in combinations(high,n)
                    if all(set(keep).intersection(a) for a in alternatives))
        forced = sorted({a[0] for a in alternatives if len(a)==1})
        cases.append([i,len(high),len(worlds),len(alternatives),seen,forced])
        print(cases[-1],flush=True)
    seal('shoal_global.json',pack(dict(cases=cases,cost=cost))+b'\n',mode=='record')
    print('work',cost,process_time()-t)


if __name__=='__main__':
    main(sys.argv[1])
