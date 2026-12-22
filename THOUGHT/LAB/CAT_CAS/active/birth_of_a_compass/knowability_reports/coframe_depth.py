"""Measure shortest first witnesses and whole-axis loss with restored independent forks.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_coframe.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compiling signed observations into new experiments and predicting unseen compositions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from coframe import acquire
from audit_reflex import digest
from coframe_world import OPS


def compact(log):
    return [{k:v for k,v in r.items() if k != 'mask'} for r in log]


def certify(world, state, before):
    log = state['history']
    axes = [world.follow(r['word'])[0] for r in log]
    minimum, depth, axis_depth, first = {}, {}, {}, {}
    links, forks = [], {}
    seen = set()
    for i,row in enumerate(log):
        axis = axes[i]
        assert ('mask' in row) == (axis not in seen)
        if i and axis not in seen:
            diffs = [v ^ world.labels[0] for v in world.labels]
            old = sum(1<<a for a in seen)
            j = next(j for j,x in enumerate(diffs) if not x & old and x & (1<<axis))
            first[i] = j
            minimum[i] = min(world.dist[a] for a in world.dist if diffs[j] & (1<<a))
            if len(row['word']) == minimum[i]:
                depth[i] = 1
            if len(row['word']) == world.dist[axis]:
                axis_depth[i] = 1
        seen.add(axis)
    for i in first:
        children = [k for k in first if log[k]['parent'] == i]
        if not children:
            continue
        forks[str(i)] = {}
        missing = {}
        for mode, weights in [('operand',before[i]),('weight',before[i-1])]:
            ask,bill = world.meter()
            alt,raw,stats,_ = acquire('live',world.d,ask,world.seed,weights,
                                      start=log[:i+1],cut=i if mode=='operand' else None)
            bill['updates'] = len(stats['checkpoints'])
            forks[str(i)][mode] = dict(log=compact(alt['history']),bill=bill,pin=digest(raw),**stats)
            missing[mode] = set(world.dist)-{world.follow(r['word'])[0] for r in alt['history']}
        for k in children:
            diff = world.labels[0] ^ world.labels[first[k]]
            relevant = {a for a in world.dist if diff & (1<<a)}
            lost = relevant <= missing['operand']
            strict = lost and i in depth and k in depth
            full = axes[k] in missing['operand'] and i in axis_depth and k in axis_depth
            if strict:
                depth[k] = depth[i]+1
            if full:
                axis_depth[k] = axis_depth[i]+1
            links.append(dict(parent=i,child=k,lost=lost,weight=relevant<=missing['weight'],
                              strict=strict,axis=full,axis_weight=axes[k] in missing['weight']))
    return dict(first={str(i):[j,minimum[i],world.dist[axes[i]]] for i,j in first.items()},
                depth=max(depth.values(),default=0),axis_depth=max(axis_depth.values(),default=0),
                weight=any(e['strict'] and e['weight'] for e in links),links=links,forks=forks)
