"""Hand-checkable lower bound on controller memory, without the training model.

FRAME: readout
OFF-FRAME: deciding which pooled sensor to buy after a stream of readings
CARRIER: catalytic_tape
REPRO: python3 -B audit_harbor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated control distinctions and transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software relay, no hardware claim
"""
from collections import Counter,defaultdict
from functools import cache
from itertools import combinations,product
from pathlib import Path
import json
import sys

from audit_graft import seal
from audit_vantage import digest,pack,ROOT
from harbor_relay import diagram
from harbor_check import verify_device

LEDGER = '7d31e9cd384d146709ad12d349d712e5c93acd114a0cd113f0c3e25413a6fdc5'
ANCHORS = '1 11 2 4 12 22 33 112 223'.split()
PROBES = list(product(range(1,4),range(3)))
MENUS = list(combinations(PROBES,2))


@cache
def histories(word):
    if not word:
        return Counter((x,x) for x in range(8))
    out = Counter()
    for (x,y),n in histories(word[:-1]).items():
        for z in range(8):
            if y.bit_count()+z.bit_count()==int(word[-1]):
                out[x,z] += n
    return out


@cache
def score(pairs):
    values = {}
    for p in PROBES:
        k,r = p
        cells = defaultdict(list)
        for x,y in pairs:
            for noise in range(4):
                a = (y%(2**k)).bit_count()+(noise%(2**r)).bit_count()
                cells[a].append(x)
        values[p] = sum(len(cell)*sum(len({(z&t).bit_count() for z in cell})==1
                       for t in range(1,8)) for cell in cells.values())
    return tuple((values[p],values[q]) for p,q in MENUS)


def oppose(u,v):
    for suffix in ('','0','1','2','3','4','5','6'):
        a,b = (frozenset(histories(w+suffix)) for w in (u,v))
        if a and b:
            for menu,((s,t),(x,y)) in enumerate(zip(score(a),score(b))):
                if (s-t)*(x-y)<0:
                    return [u,v,suffix,menu,s,t,x,y]
    return None


def deploy(program):
    rows,actions = program
    assert len(rows)==len(actions)==9 and all(len(row)==7 for row in rows)
    assert all(len(row)==36 and set(row)<={0,1} for row in actions)
    todo = [(frozenset(histories('')),0)]
    seen = set(todo)
    for pairs,c in todo:
        branches = [set() for _ in range(7)]
        for x,y in pairs:
            for z in range(8):
                branches[y.bit_count()+z.bit_count()].add((x,z))
        for a,child in enumerate(branches):
            if not child:
                continue
            k = rows[c][a]
            assert k in range(9)
            node = frozenset(child),k
            for choice,prices in zip(actions[k],score(node[0]),strict=True):
                assert prices[choice]==max(prices)
            if node not in seen:
                seen.add(node)
                todo.append(node)
    return len(seen)


def overlap_audit(devices):
    result = {}
    for case in devices:
        if not case.get('two') or any(not shared for _,shared in case['two']):
            continue
        law = case['law']
        handles,edges,_ = diagram(2,2,law)
        menus = list(combinations(product(range(1,3),range(3)),2))
        labels = verify_device(2,2,law,handles,edges,menus)
        active = {i for i,row in enumerate(labels) if any(row)}
        while True:
            prev = len(active)
            active.update(i for i,row in enumerate(edges) if active.intersection(row))
            if prev==len(active):
                break
        for _,shared in case['two']:
            assert shared and not active.intersection(shared)
        result[case['name']] = [len(active),len(case['live']['program'][0])]
    return result


def prove(record):
    raw = (ROOT/'harbor_stream.jsonl').read_bytes()
    assert digest(raw)==LEDGER
    devices = list(map(json.loads,raw.splitlines()))
    ok = [x for x in devices if 'live' in x]
    assert len(ok)==277 and all(x['live']['program']==x['cold']['program'] for x in ok)
    case, = [x for x in ok if x['name']=='sum3']
    program = case['live']['program']
    witnesses = [oppose(u,v) for u,v in combinations(ANCHORS,2)]
    assert len(witnesses)==36 and all(witnesses)
    # Each anchor must get a separate code. At capacity each later
    # history must use one of them, even if it can use several codes.
    forced = {'32':['2'],'21':['1','11'],'111':['1'],'122':['1'],'1122':['11']}
    for word,allowed in forced.items():
        for anchor in ANCHORS:
            cert = oppose(word,anchor)
            if anchor not in allowed:
                assert cert
                witnesses.append(cert)
            else:
                assert cert is None
    routes = ['2122','3211']
    dist = histories(routes[0])
    assert dist==histories(routes[1]) and len(dist)==12 and set(dist.values())=={9}
    assert {(x.bit_count(),y.bit_count()) for x,y in dist}=={(1,0),(2,1)}
    for w in routes:
        assert histories(w+'11')==Counter({k:3*n for k,n in dist.items()})
    scores = score(frozenset(dist))
    assert scores[4]==(12,6) and scores[7]==(12,12)
    assert [score(frozenset(histories(w)))[7] for w in ['1','11']]==[(28,24),(12,16)]
    rows,actions = program
    codes = []
    for w in routes:
        c = 0
        for a in map(int,w):
            c = rows[c][a]
        codes.append(c)
        assert rows[rows[c][1]][1]==c
    assert {actions[c][7] for c in codes}=={0,1}
    strict = overlap_audit(ok)
    data = dict(anchors=ANCHORS,menus=MENUS,forbidden=witnesses,allowed=forced,
                routes=routes,probability_counts=sorted([x,y,n] for (x,y),n in dist.items()),
                scores=scores,codes=codes,reached=deploy(program),binary=strict)
    seal('harbor_split.json',pack(data)+b'\n',record)
    print('bounds',len(witnesses),'codes',codes,'reachable',data['reached'],'binary',strict)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['check'],['record'])
    prove(sys.argv[1]=='record')
