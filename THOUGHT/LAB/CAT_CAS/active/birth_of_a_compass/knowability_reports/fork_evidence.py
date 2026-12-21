"""Causal path audit and reconstruction of a transferable four-reading proof.

FRAME: readout
OFF-FRAME: binary controllers with a common set of context inputs
CARRIER: catalytic_tape
REPRO: python3 -B fork_evidence.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning failed implications into new experiment choices
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from audit_fork import lines
from fork_check import contexts,direct
from fork import learn


def paths(rows,resource):
    paths,links = [],[]
    for j,row in enumerate(rows):
        live = row['live']
        paid = [len(live['asked']),live['access']][resource]
        previous = []
        for i,pair in enumerate(row['erase']):
            if pair[resource]>paid:
                links.append((i,j,paid,pair[resource]))
                previous.append(paths[i])
        paths.append(max(previous,default=[],key=len)+[j])
    return links,max(paths,key=len)


def compatible(n,truth,g):
    # Independent full-cube scan for parallel edges in opposite directions.
    sign = {}
    for x,v in enumerate(truth):
        for i in range(n):
            b = 1<<i
            if (g|x)&b or v==truth[x|b]:
                continue
            if sign.setdefault((x&g,b),v)!=v:
                return False
    return True


def witness(rows,truths):
    n = 9
    before = {g for g in contexts(n,3) if all(compatible(n,truths[i],g) for i in (0,2,3))}
    retained = {g for g in before if compatible(n,truths[1],g)}
    assert len(before)==18 and retained=={268,328}
    actual = truths[4]
    # Vary every one of the 512 target values independently. Complete all
    # other values identically. Check the full altered truth functions.
    witnesses = {}
    for x in range(1<<n):
        rival = actual[:]
        rival[x] ^= 1
        witnesses[x] = {g for g in before if compatible(n,rival,g)}
    needed = {x for x,v in witnesses.items() if v}
    kept = {x for x,v in witnesses.items() if v&retained}
    assert len(needed)==381 and len(kept)==256
    assert witnesses[511]=={25,41,56}
    live = rows[4]['live']
    assert len(live['asked'])==371 and live['access']==8
    assert kept<=dict(live['asked']).keys()
    # Seek a single conflict among actual readings of device index 1
    # which rejects all explanations allowing a flip at input 511.
    seen = dict(rows[1]['live']['asked'])
    hits = []
    for i in range(n):
        b = 1<<i
        edges = [x for x in seen if x&b and x^b in seen and seen[x]!=seen[x^b]]
        for x,y in combinations(edges,2):
            if seen[x]==seen[y]:
                continue
            support = b|(x^y)
            if not any(g&support for g in witnesses[511]):
                hits.append((support,b,x,y))
    support,b,x,y = min(hits)
    assert support==326 and len(hits)==12
    four = [(p,seen[p]) for p in (x^b,x,y^b,y)]
    assert all(truths[1][p]==v for p,v in four)
    narrowed = {g for g in before if g&support}
    assert retained<=narrowed and not narrowed&witnesses[511]
    assert any(x.bit_count()==8 for x in kept)
    print('four readings',four,'clause',support,'sets',len(before),len(narrowed),len(retained))
    print('forcing last input',sorted(witnesses[511]),'must',len(needed),len(kept))


def main():
    root = Path(__file__).parent
    rows = json.loads((root/'fork_stream.json').read_bytes())
    series = [row for name,line in rows.items() if name!='slope' for row in line]
    small = json.loads((root/'fork_small.json').read_bytes())
    print('small',len(small),sum(bool(gs) for _,gs,_ in small))
    assert rows['slope'][0]['live']['front']==[1,2]
    # Post-run twin. Agree everywhere except the failed consequence.
    alternate = [14>>x&1 for x in range(16)]
    model,run = learn(4,1,alternate.__getitem__,[0])
    assert model==alternate==direct(4,contexts(4,1),run['asked'])[0]
    original = rows['slope'][0]['live']['asked']
    left,right = dict(original),dict(run['asked'])
    assert [x for x in left if left[x]!=right[x]]==[3]
    print('twin 14 adds settings',sorted(right.keys()-left.keys()))
    for name,line in rows.items():
        print(name,'readings',paths(line,0),'width',paths(line,1))
    print('services, live, cold, full, flat, flat correct, mandatory',
          len(series),sum(len(t['live']['asked']) for t in series),
          sum(t['cold']['paid'] for t in series),sum(t['full'] for t in series),
          sum(t['flat']['paid'] for t in series),sum(t['flat']['correct'] for t in series),
          sum(t['must'] for t in series))
    print('lower count, lower peak, cold bound above cost, changed survivor sets',
          sum(t['cold']['paid']>len(t['live']['asked']) for t in series),
          sum(t['cold']['peak']>t['width'] for t in series),
          sum(t['blank'][0]>len(t['live']['asked']) for t in series),
          sum(t['before']>t['after'] for t in series))
    print('revisions',Counter(e['challenged'] for t in series for e in t['live']['events']))
    print('work',sum((Counter(t['live']['work']) for t in series),Counter()),
          'peak',max(t['live']['work']['largest'] for t in series),'fits',sum(t['fits'] for t in series))
    print('bytes',sum(t['size'] for line in rows.values() for t in line))
    witness(rows['table9'],next(line for name,n,k,line in lines() if name=='table9'))


if __name__=='__main__':
    assert __debug__
    main()
