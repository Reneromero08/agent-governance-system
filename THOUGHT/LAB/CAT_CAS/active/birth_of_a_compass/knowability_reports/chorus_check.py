"""Read the count certificates without the predictor, then test every projection.

FRAME: readout
OFF-FRAME: aggregate observations on renewable binary product networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_chorus.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing projections from conflicts and testing their limits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new software instrument, no hardware claim
"""
from collections import Counter
import json
from pathlib import Path
from random import Random

import numpy as np

ROOT = Path(__file__).resolve().parent
WIDTH = np.array([m.bit_count() for m in range(4096)])


def transform(v):
    for k in range(12):
        a = v.reshape(-1,2,1<<k)
        lo,hi = a[:,0].copy(),a[:,1].copy()
        a[:,0],a[:,1] = lo+hi,lo-hi
    return v


def optimum(catalogue,prior):
    # XOR convolution counts ordered opposite-label examples by difference.
    # A mask fails iff its complement contains one of these differences.
    x = list(catalogue)
    y = np.array(list(catalogue.values()),dtype=np.int64)
    u = np.zeros((6,4096),dtype=np.int64)
    v = np.zeros_like(u)
    u[:,x] = (y>>np.arange(6)[:,None])&1
    v[:,x] = 1-u[:,x]
    bad = transform(transform(u)*transform(v))
    assert np.all(bad>=0) and not np.any(bad%4096)
    bad //= 4096
    for k in range(12):
        a = bad.reshape(-1,2,1<<k)
        a[:,1] += a[:,0]
    best = []
    for p,cost in zip(prior,bad):
        assert cost[0]==0
        allowed = cost[::-1]==0
        m = int(np.argmin(np.where(allowed,13*WIDTH-WIDTH[np.arange(4096)&p],999)))
        best.append(m)
    return best


def recover(n,raw):
    # The only evidence used here is membership and six counts. No
    # forecasts, split labels, true law, or selected proof mode are needed.
    obs = {tuple(s):c for s,c in raw}
    assert len(obs)==len(raw)
    for ids,c in obs.items():
        assert ids and tuple(sorted(set(ids)))==ids and 0<=ids[0]<=ids[-1]<n
        assert len(c)==6 and all(0<=v<=len(ids) for v in c)
    root = tuple(range(n))
    def decode(k,ids,value):
        if value==0 or value==len(ids):
            return set(ids) if value else set()
        lo = ids[:len(ids)//2]
        if lo not in obs:
            return None
        a = obs[lo][k]
        b = value-a
        assert 0<=b<=len(ids)-len(lo)
        u = decode(k,lo,a)
        if u is None:
            return None
        v = decode(k,ids[len(lo):],b)
        return None if v is None else u|v
    result = [0]*n
    for k in range(6):
        if root in obs:
            total = obs[root][k]
            ones = decode(k,root,total)
            if ones is None:
                for s,c in obs.items():
                    if s==root:
                        continue
                    a = decode(k,s,c[k])
                    if a is None:
                        continue
                    part = set(s)
                    b = decode(k,tuple(i for i in root if i not in part),total-c[k])
                    if b is not None:
                        ones = a | b
                        break
            assert ones is not None
        else:
            used,ones = set(),set()
            for s,c in obs.items():
                if used.isdisjoint(s):
                    bits = decode(k,s,c[k])
                    assert bits is not None
                    ones |= bits
                    used.update(s)
            assert len(used)==n
        for j in ones:
            result[j] |= 1<<k
    for s,c in obs.items():
        assert all(sum((result[i]>>k)&1 for i in s)==c[k] for k in range(6))
    return result


def verify(e,prior):
    live = e['live']
    held = list(e['stock'])
    rng = Random(7301)
    catalogue = {}
    plan = []
    pos = 0
    edits = {(c['block'],c['field']):c for c in live['edits']}
    streaks = [0]*6
    best = 0
    stats = Counter()
    prev = [0]*6
    while True:
        todo = [a+64*b for a in held for b in held if a+64*b not in catalogue]
        if not todo:
            break
        rng.shuffle(todo)
        while todo:
            size = min(len(todo),max(16,len(catalogue)))
            part,todo = todo[:size],todo[size:]
            block = live['blocks'][pos]
            assert block['size']==size
            masks = optimum(catalogue,prior)
            assert masks==block['masks']
            for k,m in enumerate(masks):
                if m.bit_count()>max(2,prev[k].bit_count()):
                    cut = edits.pop((pos,k))
                    assert cut['old']==prev[k]
                    good = cut['changed'] and cut['delta']>0
                    stats['help' if good else 'hurt' if cut['delta']<0 else 'tie'] += 1
                    stats['extra mixes'] += cut['mixes']
                    stats['extra bits'] += cut['bits']
                    streaks[k] = streaks[k]+1 if good else 0
                    best = max(best,streaks[k])
            prev = masks
            obs = live['receipts'][pos]
            values = recover(size,obs)
            mixes = sum(len(s) for s,c in obs)
            bits = 6*sum(len(s).bit_length() for s,c in obs)
            assert (len(obs),mixes,bits,mixes+8*(bits//6))==tuple(
                block[k] for k in ('calls','mixes','bits','price'))
            stats['blocks'] += 1
            stats[block['proof']] += 1
            stats['wrong forecasts'] += block['misses']
            catalogue.update(zip(part,values,strict=True))
            pos += 1
        for x,y in catalogue.items():
            if y not in held:
                plan.append([x%64,x//64,y])
                held.append(y)
    assert not edits and pos==len(live['blocks'])==len(live['receipts'])
    assert plan==live['program'] and len(held)==live['items']
    final = optimum(catalogue,prior)
    assert final==live['masks']
    for k,wits in enumerate(live['witness']):
        assert all(((catalogue[x]^catalogue[y])>>k)&1 for x,y in wits)
    assert set(catalogue)=={a+64*b for a in held for b in held}
    assert all(live[k]==e['neg'][k] for k in ('pin','program','total'))
    stats['entries'] = len(catalogue)
    stats['defects'] = sum(x in catalogue for x,k in e['faults'])
    for arm in ('live','single','bits','group','two','cold','neg'):
        v = e[arm]
        assert v['program']==plan
        assert v['mixes']==2*len(plan)+sum(z['mixes'] for z in v['blocks'])
        assert v['bits']==sum(z['bits'] for z in v['blocks'])
        assert v['total']==v['mixes']+8*(v['bits']//6)
    return final,stats,best,catalogue


def main():
    assert __debug__
    events = list(map(json.loads,(ROOT/'chorus_stream.jsonl').read_text().splitlines()))
    prior = [0]*6
    total = Counter()
    for index,e in enumerate(events):
        if not index%6:
            group = Counter()
        prior,s,streak,table = verify(e,prior)
        group.update(s)
        total.update(s)
        print(e['seed'],streak,[m.bit_count() for m in prior],s['defects'])
        if index%6==5:
            print(group)
    print(total)
    for arm in ('live','two','single','group','bits','cold'):
        print(arm,[sum(e[arm][k] for e in events) for k in ('total','mixes','calls','bits')],
              max(e[arm]['serialized'] for e in events))


if __name__=='__main__':
    main()
