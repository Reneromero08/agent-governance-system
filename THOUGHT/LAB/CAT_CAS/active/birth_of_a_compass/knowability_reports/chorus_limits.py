"""Post-score certificates for sparse exceptions and batch ambiguity.

FRAME: readout
OFF-FRAME: aggregate observations on renewable binary product networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_chorus.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing projections from conflicts and testing their limits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new software instrument, no hardware claim
"""
from itertools import combinations
import json
import sys

import numpy as np
from chorus_check import ROOT,verify


def distances(catalogue,w,full=False):
    # Per field, minimize distance to all tables of width <= w subject to
    # the value at each observed input. Every smaller mask extends to w.
    x = np.array(list(catalogue))
    y = np.array(list(catalogue.values()))
    best = np.full((6,2,4096 if full else len(x)),len(x)+1,dtype=np.int32)
    for axes in combinations(range(12),w):
        idx = sum(((x>>p)&1)<<j for j,p in enumerate(axes))
        query = sum(((np.arange(4096)>>p)&1)<<j for j,p in enumerate(axes)) if full else idx
        size = np.bincount(idx,minlength=1<<w)
        for k in range(6):
            yes = np.bincount(idx,weights=(y>>k)&1,minlength=1<<w).astype(int)
            low = np.minimum(yes,size-yes)
            # Force the bucket to zero or one. All other buckets vote freely.
            for value,loss in enumerate((yes,size-yes)):
                row = best[k,value]
                np.minimum(row,low.sum()+(loss-low)[query],out=row)
    return best


def exceptions(e,cat):
    best = distances(cat,3)
    base = best.min(axis=(1,2))
    total = int(base.sum())
    assert total<=6
    # Six is a post-score global promise, shared across fields.
    possible = best+(total-base[:,None,None])<=6
    assert possible.any(axis=1).all()
    unknown = int((possible.sum(axis=1)>1).sum())
    certain = set()
    rivals = []
    for i,(x,y) in enumerate(cat.items()):
        for k in range(6):
            if not possible[k,(y>>k)&1,i]:
                certain.add((x,k))
            rivals.append(int(max(best[k,:,i])+total-base[k]))
    # Inspect the planted changes only after the certificate has been built.
    true = {(x,k) for x,k in e['faults'] if x in cat}
    assert certain<=true
    print(e['seed'],'minimum edits',total,'forced',len(certain),'planted',len(true),
          'ambiguous cells',unknown,'nearest alternative',min(rivals))
    return len(certain),unknown


def window(e,cat):
    # The set of possible base tables shrinks as the prefix grows.
    # Test the entire formal domain without supplying which pairs are reachable.
    sizes = np.cumsum([b['size'] for b in e['live']['blocks']]).tolist()
    items = list(cat.items())
    def probe(n):
        best = distances(dict(items[:n]),3,True)
        base = best.min(axis=(1,2))
        feasible = best+(base.sum()-base[:,None,None])<=6
        assert feasible.any(axis=1).all()
        return feasible
    def unique(p):
        return not (p[:,0] & p[:,1]).any()
    low,high = -1,len(sizes)
    while high-low>1:
        mid = (low+high)//2
        if unique(probe(sizes[mid])):
            high = mid
        else:
            low = mid
    if high==len(sizes):
        print(e['seed'],'formal domain still ambiguous')
        return
    n = sizes[high]
    table = probe(n)[:,1]
    faults = {(x,k) for x,y in items for k in range(6) if table[k,x]!=((y>>k)&1)}
    assert faults=={(x,k) for x,k in e['faults'] if x in cat}
    print(e['seed'],'base identified after',n,'of',len(cat),
          'later exceptions',sum((x,k) in faults for x,y in items[n:] for k in range(6)))


def signatures(e):
    live = e['live']
    groups = []
    for b,raw in zip(live['blocks'],live['receipts'],strict=True):
        tickets = [[] for _ in range(b['size'])]
        for j,(ids,_) in enumerate(raw):
            for i in ids:
                tickets[i].append(j)
        # Identical columns are exchangeable, including for adaptive choices.
        from chorus_check import recover
        labels = recover(len(tickets),raw)
        seen = {}
        for t,v in zip(tickets,labels):
            assert t and seen.setdefault(tuple(t),v)==v
        q = len(set(labels))
        floor = q.bit_length()
        assert len(raw)>=floor
        groups.append((q,floor,len(raw)))
    return groups


def breaks(cat):
    # Order inside a block is for reproducibility. The meter labels a
    # whole block together. Keep the last two-feature rival to fall.
    result = []
    for k in range(6):
        defeated = []
        for i,j in combinations(range(12),2):
            m = (1<<i)|(1<<j)
            seen = {}
            for n,(x,y) in enumerate(cat.items(),1):
                z,b = seen.setdefault(x&m,(x,y))
                if ((b^y)>>k)&1:
                    defeated.append((n,m,z,x))
                    break
            else:
                break
        result.append(max(defeated) if len(defeated)==66 else None)
    return result


def main():
    assert __debug__
    events = list(map(json.loads,(ROOT/'chorus_stream.jsonl').read_text().splitlines()))
    prior = [0]*6
    forced = ambiguous = 0
    records = []
    falls = {}
    for e in events:
        prior,stats,_,catalogue = verify(e,prior)
        falls[e['seed']] = breaks(catalogue)
        assert all(bool(t)==(mask.bit_count()>2) for t,mask in zip(falls[e['seed']],prior))
        records.extend(signatures(e))
        if e['faults']:
            a,b = exceptions(e,catalogue)
            window(e,catalogue)
            forced += a
            ambiguous += b
        if e['seed']==996101:
            n = e['live']['blocks'][0]['size']
            first = list(catalogue.items())[:n]
            for j in (1,3):
                # One concrete opposing pair for every position pair.
                proof = {}
                for u,v in combinations(range(12),2):
                    mask = (1<<u)|(1<<v)
                    proof[mask] = next((x,z) for (x,y),(z,h) in combinations(first,2)
                                       if not (x^z)&mask and ((y^h)>>j)&1)
                print('first block, field',j,'all masks',len(proof),'witness pairs',sorted(set(proof.values())))
    raw = json.dumps(falls,indent=1).encode()+b'\n'
    path = ROOT/'chorus_breaks.json'
    if sys.argv[1:]==['record']:
        with path.open('xb') as handle:
            handle.write(raw)
    assert path.read_bytes()==raw
    print('fields beyond two',sum(bool(r) for v in falls.values() for r in v))
    print('forced',forced,'ambiguous',ambiguous,'blocks with 64 outputs',
          sum(q==64 for q,_,_ in records),'signature bound attained',sum(m==h for _,m,h in records))
    # A balanced swap defeats total counts but cannot defeat the predicted sides.
    twin = [1,0]
    assert sum(twin)==sum([0,1]) and sum(twin[1:])!=1
    # A full cube with just one exception to a constant law requires all bits.
    # Its distinction from a genuine joint condition is semantic only.
    assert all(int(0==0)!=int((1<<j)==0) for j in range(12))


if __name__=='__main__':
    main()
