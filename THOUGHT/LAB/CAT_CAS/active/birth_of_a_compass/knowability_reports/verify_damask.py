"""Reconstruct executable programs, likelihood distinctions and downstream losses.

FRAME: readout
OFF-FRAME: one-pass observation of the Repair Geometry sensor
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_damask.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve downstream decisions by revising the measurement itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with the published simulated sensor
"""
from collections import defaultdict
from itertools import combinations

import numpy as np
from _lib.likelihood import pool,proportional
from _lib.modular_rank import rank_mod
from damask import N,WORDS,BITS,read,run,programs


def replay(table):
    # Each entry in a layer is a reachable prefix rather than a full word.
    levels = [np.zeros(1,dtype=int)]
    for transitions in table:
        prev = levels[-1]
        levels.append(np.concatenate([transitions[2*prev],transitions[2*prev+1]]))
    return levels


def cells(law,ids):
    _,dense = np.unique(ids,return_inverse=True)
    sums = pool(law,dense)
    return sums,proportional(sums)[dense]


def linked(levels,vectors):
    # If two words have the same state and suffix, no possible replacement
    # for the remaining transitions can distinguish their terminal responses.
    for a in range(len(levels)-2):
        for cut in range(5,11):
            before,middle,last = [q[cut] for q in levels[a:a+3]]
            groups = defaultdict(list)
            for i,x in enumerate(before):
                groups[int(x)].append(i)
            for group in groups.values():
                if len(group)<3:
                    continue
                for x,y in combinations(group,2):
                    if middle[x]!=middle[y] or last[x]==last[y]:
                        continue
                    for z in group:
                        if middle[x]==middle[z] or last[z] in (last[x],last[y]):
                            continue
                        for suffix in range(0,N,1<<cut):
                            words = [x+suffix,y+suffix,z+suffix]
                            ids = [v[words].astype(int).tolist() for v in vectors]
                            if ids[a+1][0]==ids[a+1][2]:
                                continue
                            if len(set(ids[a+2]))<3 or len(set(ids[-1]))<3:
                                continue
                            assert len(set(ids[a]))==1 and ids[a+1][0]==ids[a+1][1]
                            return dict(cut=cut,first=a,words=words,classes=ids,
                                        prefix_states=[q[cut][[x,y,z]].tolist() for q in levels])
    return None


def audit(model,plan,receipts,raw_words):
    law = model.a
    histories = [plan['seed']]+[r['code'] for r in plan['learned'] if r['changes']]
    stages = [replay(read(code)) for code in histories]
    vectors = [cells(law,layer[-1])[1] for layer in stages]
    witness = linked(stages,vectors)
    outputs = {}
    noise = 0
    for mode,table in programs(plan).items():
        outputs[mode] = replay(table)[-1]
        assert np.array_equal(outputs[mode],run(table,BITS))
        conjugate = 15-table.reshape(11,16,2)[:,::-1,:].reshape(11,32)
        noise += int(not np.array_equal(outputs[mode],15-run(conjugate,BITS,15)))
    outputs['full'] = WORDS
    ranks,counts = {},{}
    for mode,ids in outputs.items():
        _,dense = np.unique(ids,return_inverse=True)
        sums = pool(law,dense)
        ranks[mode] = int(rank_mod(sums[:,1:]))
        counts[mode] = len(set(proportional(sums)))
        base = np.array([int(n)/model.den for n in sums[:,0]])
        mean = np.array([[int(x)/int(row[0]) for x in row[1:]] for row in sums])
        system = np.eye(11)/N+mean.T@(base[:,None]*mean)
        for item,words in zip(receipts,raw_words,strict=True):
            hist = np.bincount(dense[words],minlength=len(base))
            code = np.bincount(ids[words],minlength=N if mode=='full' else 16)
            assert code.tolist()==item['counts'][mode]
            estimate = np.linalg.solve(system,hist@mean/N)
            expected = np.clip(np.rint(4096*estimate),-4096,4096).astype(int)
            assert expected.tolist()==item['pred'][mode]
    return dict(noise=noise,ranks=ranks,cells=counts,witness=witness,
                signal=int(witness is not None and ranks['live']==11))
