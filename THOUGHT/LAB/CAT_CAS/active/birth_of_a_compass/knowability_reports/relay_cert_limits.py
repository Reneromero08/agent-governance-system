"""Retrospective evidence-only check of unresolved rare-light panels.

FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay_cert.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using measured contradictions to design later tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim
"""
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def residual(measurements,summary):
    paid = dict(measurements)
    basis = [1<<e['button'] for e in summary['events'] if 'rank' in e]
    assert len(basis)==12
    table = [0]
    for p in basis:
        table += [x^p for x in table]
    assert Counter(paid[x] for x in table)=={0:4095,1:1}
    # The full table with a single light separates its own 4096 rows.
    # Thus any equal light elsewhere must return to the same state.
    hit = next(x for x in table if paid[x]==1)
    pivots = {}

    def insert(x,role):
        while x and x.bit_length() in pivots:
            y,r = pivots[x.bit_length()]
            x ^= y
            role ^= r
        if not x:
            assert not role
            return False
        pivots[x.bit_length()] = (x,role)
        return True

    for x,v in measurements:
        if v:
            insert(hit^x,0)
    neutral = len(pivots)
    for i,x in enumerate(basis):
        assert insert(x,1<<i)
    free = []
    for i in range(48):
        if (1<<i).bit_length() not in pivots:
            assert insert(1<<i,1<<(12+len(free)))
            free.append(i)
    assert len(pivots)==48

    def coords(x):
        y = 0
        while x:
            p,d = pivots[x.bit_length()]
            x ^= p
            y ^= d
        return y

    excluded = [set() for _ in range(1<<len(free))]
    for x,v in measurements:
        mask,role = divmod(coords(x^hit),4096)
        if mask:
            assert not v
            excluded[mask].add(role)
        else:
            assert (role==0)==bool(v)
    print('hits',sum(paid.values()),'neutral rank',neutral,'free buttons',free,
          'distinct restrictions',list(map(len,excluded)))
    if not free:
        return 1
    assert len(free)==3
    all_roles = set(range(4096))
    bound = 0
    evidence = None
    for a in sorted(all_roles-excluded[1]):
        # After one choice there are just three constraints on b, c and b+c.
        bset = all_roles-excluded[2]-{x^a for x in excluded[3]}
        cset = all_roles-excluded[4]-{x^a for x in excluded[5]}
        forbid_sum = excluded[6] | {x^a for x in excluded[7]}
        bound += min(len(bset),len(cset))*max(0,max(len(bset),len(cset))-len(forbid_sum))
        if evidence is None:
            for b in sorted(bset):
                survivors = sorted(cset-{b^u for u in forbid_sum})
                if len(survivors)>1:
                    evidence = [(a,b,c) for c in survivors[:2]]
                    break
    assert evidence
    witness = hit^(1<<free[2])^table[evidence[0][2]]
    assert witness not in paid
    outputs = []
    for a,b,c in evidence:
        def world(x):
            mask,role = divmod(coords(x^hit),4096)
            return int(role==([0,a,b,a^b,c,a^c,b^c,a^b^c][mask]))
        assert all(world(x)==y for x,y in measurements)
        outputs.append(world(witness))
    assert outputs==[1,0]
    print('two completions',evidence,'unpaid setting',witness,'answers',outputs)
    return max(2,bound)


def run():
    rows = list(map(json.loads,(ROOT/'relay_cert_stream.jsonl').read_text().splitlines()))
    old = rows[0]['retrospective']
    assert residual(old['paid'],old['summary'])==1
    for row in rows[-3:-1]:
        lower = residual(row['live_paid'],row['arms']['live'])
        print(row['seed'],'compatible response maps at least',lower)


if __name__=='__main__':
    assert __debug__
    run()
