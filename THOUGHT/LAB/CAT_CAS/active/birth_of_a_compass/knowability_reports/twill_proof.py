"""Post hoc replication of relay floor, pair ancestry and stronger linear recourse.

FRAME: readout
OFF-FRAME: local communication on archived binary fields
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B twill_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize new local measurements from observed indistinguishability
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
"""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from math import comb
import json

import numpy as np
from audit_graft import digest,open_record
from audit_twill import extract,exclusions,KIND


def extend(i,p):
    y,x = divmod(i,16)
    return 16*((y+p)%16)+(x+1-p)%16


def all_patterns():
    # Enumerate only schedules using every opportunity for a fresh observation.
    # Any shorter attainable support can be extended without merging any pair.
    sets = {((0,0),)}
    for _ in range(8):
        sets = {tuple(sorted(group+(new,))) for group in sets for x,y in group
                for new in ((x,y+1),(x+1,y)) if new not in group}
    return np.array(sorted(sets))


def relay_cost(bits,patterns):
    # Alternate check via direct evaluation of all nine-sample records.
    grid = np.array(bits).reshape(16,16)
    batch = np.zeros((len(patterns),256),dtype=np.int64)
    y,x = np.divmod(np.arange(256),16)
    for off in patterns.transpose(1,0,2):
        batch = 2*batch+grid[(y+off[:,1,None])%16,(x+off[:,0,None])%16]
    groups = batch+512*np.arange(len(patterns))[:,None]
    counts = np.bincount(groups.ravel(),minlength=len(patterns)*512).reshape(-1,512)
    return int((counts*(counts-1)).sum(1).min()//2)


def differences(history,pairs,ports):
    for p in ports:
        history = [history[extend(i,p)] for i in range(256)]
    words = [history[i]^history[j] for i,j in pairs]
    span = [0]
    for j in range(7):
        bit = sum(((x>>j)&1)<<k for k,x in enumerate(words))
        span += [v^bit for v in span]
    return span


def affine_recourse(prefix):
    buckets = defaultdict(list)
    for i,v in enumerate(prefix):
        buckets[v].append(i)
    pairs = [pair for g in buckets.values() for pair in combinations(g,2)]
    one = [differences(prefix,pairs,[p]) for p in range(2)]
    opt = len(pairs)
    for p in range(2):
        for q in range(2):
            delayed = differences(prefix,pairs,[p,q])
            for first,hop in zip(one[p],delayed,strict=True):
                # The last affine rule can include or omit the new bit.
                # Constant offsets cancel in pair differences.
                gain = max((first|value).bit_count() for value in one[q])
                gain = max(gain,max((first|(value^hop)).bit_count() for value in one[q]))
                opt = min(opt,len(pairs)-gain)
    return opt


def ancestry(bits,plan,entry):
    # Build actual histories and simultaneous full observations without offsets.
    history = [bits]
    universal = [bits]
    for p,m in plan['commands']:
        prev,full = history[-1],universal[-1]
        mask = set(m)
        history.append([2*v+int(prev[extend(i,p)] in mask) for i,v in enumerate(prev)])
        records = [(v,full[extend(i,0)],full[extend(i,1)]) for i,v in enumerate(full)]
        names = {v:k for k,v in enumerate(sorted(set(records)))}
        universal.append([names[v] for v in records])
    assert history[-1]==plan['final']
    for rows,costs in ((history,entry['values']['live']),(universal,entry['blind'])):
        assert [sum(comb(n,2) for n in Counter(x).values()) for x in rows]==costs
    chain = []
    if entry['links']:
        witness = entry['links'][-1]
        i,j = witness['receivers']
        for t in range(witness['t'],-1,-1):
            assert history[t][i]!=history[t][j]
            chain.append([t,i,j,history[t][i],history[t][j]])
            if t:
                assert universal[t-1][i]==universal[t-1][j]
                p = plan['commands'][t-1][0]
                i,j = extend(i,p),extend(j,p)
    return history[6],chain[::-1]


def main():
    assert __debug__
    packet = open_record(Path('twill.holo').read_bytes(),
                         '41b364e7eaffa5b4a7aca2c743b3f1a1194de0a9312fbfcf1006fc8e92e20ce9',KIND)
    raw = Path('twill_ledger.json').read_bytes()
    assert digest(raw)=='7296aa59b908980eb6601b71c35e831a3f012627cc9061c3e17801f40bafd06b'
    ledger = json.loads(raw)
    seen = exclusions()
    patterns = all_patterns()
    print('maximal relay supports',len(patterns))
    for k,f in [('twill-code',0),('twill-images',2)]:
        values = []
        for i,((meta,bits),saved,c) in enumerate(zip(extract(f,seen),packet[k],ledger[k],strict=True)):
            assert meta==saved['file']
            assert relay_cost(bits,patterns)==c['relay']
            prefix,path = ancestry(bits,saved['logs']['live'],c)
            if c['success']:
                values.append((i,c['values']['live'][-1],affine_recourse(prefix)))
                if i==0:
                    print(k,meta['path'],path)
        print(k,values)


if __name__=='__main__':
    main()
