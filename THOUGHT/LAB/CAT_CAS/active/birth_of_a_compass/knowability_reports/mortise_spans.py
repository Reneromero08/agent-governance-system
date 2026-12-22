"""Independently challenge all strict positives under a spelling prohibition.

FRAME: readout
OFF-FRAME: exact access under deletion of previously discovered relations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error mortise_spans.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test necessity of an observed relation after recompilation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
from collections import defaultdict
from itertools import combinations
from random import Random
from time import monotonic
import json
import sys

from mortise import (MODES,ROOT,blocks,open_record,SHA,KIND,pack,seal,history,
                     swap,edges,apply,join,scan,basis,compatible,digest)
from mortise_check import terms

PIN = '0b2b6aaed78ce9095f58b8018b80582bf00221e4995699b4ccb65f944124a72d'


def swap_rows(rows,n):
    # One canonical cut per unequal exchange, immediately before the
    # second or later disagreement, after n-1 common symbols.
    for i,j in combinations(range(len(rows)),2):
        x,y = rows[i],rows[j]
        last = None
        for k,(a,b) in enumerate(zip(x,y,strict=True)):
            if a==b:
                continue
            if last is not None and k-last>=n:
                yield (k,i,j),[x,y],[x[:k]+y[k:],y[:k]+x[k:]]
            last = k


def candidates(rows,states):
    first,second = (s[2] for s in states[:2])
    table = states[0][3]
    options = defaultdict(set)
    count = 0
    for key,x,y in swap_rows(rows,2):
        assert scan(x)==scan(y)
        left,right = scan(apply(x,first)),scan(apply(y,first))
        # Every disappearing eligible edge itself satisfies the change test.
        absent = frozenset((a,b) for (a,b),c in left.items()
                           if min(a,b)>=0 and a!=b and (a in first or b in first)
                           and c==table[a,b] and not right[a,b])
        if absent:
            count += 1
            for p in absent:
                options[p].add(absent)
    assert count
    for key,x,y in swap_rows(rows,4):
        assert scan(x)==scan(y)
        x,y = apply(x,first),apply(y,first)
        assert scan(x)==scan(y)
        u,v = scan(apply(x,second)),scan(apply(y,second))
        changed = {k for edge in u.keys()|v.keys() if u[edge]!=v[edge] for k in edge}
        if not any(k in second and set(second[k])&first.keys() for k in changed):
            continue
        diff = terms(x)
        diff.subtract(terms(y))
        active = {z for (z,a,b),n in diff.items() if n}
        assert active
        seed = min(active,key=len)
        possible = set().union(*(options[p] for p in seed))
        winners = [d for d in possible if all(d&z for z in active)]
        if winners:
            yield key,winners


def literal(row,actions):
    out,skip = [],False
    for k,u in enumerate(row):
        if skip:
            skip = False
        elif k+1<len(row) and (u,row[k+1]) in actions:
            out.append(actions[u,row[k+1]])
            skip = True
        else:
            out.append(u)
    return out


def letters():
    return {j:bytes([j]) for j in range(256)}


def verify(rows,other,ban,recipe):
    vocab = letters()
    a,b = rows,other
    assert len(recipe)==2
    for selected in recipe:
        selected = list(map(tuple,selected))
        if not compatible(selected) or len(set(selected))!=len(selected):
            return False
        index = {p:k for k,p in enumerate(selected,len(vocab))}
        assert edges(a)==edges(b)
        for (x,y),k in index.items():
            expanded = vocab[x]+vocab[y]
            if any(word in expanded for word in ban):
                return False
            vocab[k] = expanded
        a = [literal(r,index) for r in a]
        b = [literal(r,index) for r in b]
    for old,new in ((rows,a),(other,b)):
        assert [bytes(r) for r in old]==[b''.join(vocab[k] for k in r) for r in new]
    return edges(a)!=edges(b)


def challenge(rows,other,ban,saved,original):
    if verify(rows,other,ban,saved):
        return -1,saved
    rng = Random(31831)
    for attempt in range(256):
        v = letters()
        if attempt<4:
            pairs = original[attempt]
        else:
            colors = {i for i in range(256) if rng.getrandbits(1)}
            pairs = {(a,b) for a,b in edges(rows) if a in colors and b>=0 and b not in colors}
        first = sorted(p for p in pairs if bytes(p) not in ban)
        rules = dict(enumerate(first,256))
        v.update({k:bytes(p) for k,p in rules.items()})
        a,b = join(rows,rules),join(other,rules)
        assert edges(a)==edges(b)
        for c in basis(a,b):
            if all(word not in v[x]+v[y] for word in ban for x,y in c):
                recipe = [first,c]
                assert verify(rows,other,ban,recipe)
                return attempt,recipe
    return 256,None


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = monotonic()
    packet = open_record((ROOT/'linotype.holo').read_bytes(),SHA,KIND)
    prior = (ROOT/'mortise.json').read_bytes()
    assert digest(prior)==PIN
    data = json.loads(prior)
    out = []
    seen = set()
    for k,ext in [('splice-python',b'.py'),('splice-lean',b'.lean')]:
        for i,((tag,rows),bank,row) in enumerate(zip(blocks(ext,seen),packet[k],data[k],strict=True)):
            assert tag==bank['source']
            logs = {m:history(rows,bank[m],m) for m in MODES}
            programs = [set(logs[m][0][2].values()) for m in MODES]
            for m,states in logs.items():
                totals = [s.get('strict',0) for s in row[m]['stats']]
                if not any(totals):
                    continue
                assert totals==[0,totals[1],0,0]
                saved = row[m]['witnesses']['strict'][1]['rewrite']['route']
                words = letters()
                words.update({z:bytes(p) for z,p in states[0][2].items()})
                found = list(candidates(rows,states))
                assert len(found)==totals[1]
                for key,winners in found:
                    ban = {words[x]+words[y] for d in winners for x,y in d}
                    other = swap(rows,(2,*key))
                    trial,recipe = challenge(rows,other,ban,saved,programs)
                    case = dict(group=k,index=i,arm=m,target=key,sets=len(winners),
                                ban=sorted(s.hex() for s in ban),proposal=trial)
                    print(case,flush=True)
                    if trial!=-1:
                        case['substitute'] = recipe
                    out.append(case)
    assert len(out)==10
    seal('mortise_spans.json',pack(out)+b'\n',mode=='record')
    print('wall',monotonic()-start)


if __name__=='__main__':
    main(sys.argv[1])
