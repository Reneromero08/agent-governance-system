"""Check two original cuts and a planner-only cut for each learned edge.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_continuations.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, falsifying partition closure and reusing experimental continuations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from coframe_depth import compact
from audit_reflex import digest
from continuations import acquire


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
        for mode, weights in [('operand',before[i]),('weight',(before[i-1][0],before[i][1]))]:
            ask,bill = world.meter()
            alt,raw,stats,_ = acquire('live',world.d,ask,world.seed,weights,
                                      start=log[:i+1],cut=i if mode=='operand' else None)
            bill['updates'] = stats['updates']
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


def cuts(world,state,before):
    log = state['history']
    trials = {}
    for i in range(1,len(log)-1):
        ask,bill = world.meter()
        alt,raw,stats,_ = acquire('live',world.d,ask,world.seed,before[i],
                                  start=log[:i+1],absorb=i)
        bill['updates'] = stats['updates']
        trials[str(i)] = dict(suffix=compact(alt['history'][i+1:]),bill=bill,pin=digest(raw),**stats)
    return trials


def routes(world,log,trials,words,answers):
    def edge(x,a):
        return (min(x,world.links[a][x]),a)
    def purchased(r):
        return edge(world.follow(r['word'][:-1])[0],r['word'][-1])
    order = {purchased(r):i for i,r in enumerate(log) if i}
    assert len(order)==len(log)-1
    retained = {int(i):{purchased(r) for r in log[1:int(i)+1]+t['suffix']}
                for i,t in trials.items()}
    result = {}
    for k,(word,ans) in enumerate(zip(words,answers,strict=True)):
        if ans!='+':
            continue
        u,peak = 0,0
        runs = []
        for a in word:
            key = edge(u,a)
            i = order[key]
            if i>peak:
                if peak and key not in retained[peak]:
                    runs[-1].append(i)
                else:
                    runs.append([i])
                peak = i
            u = world.links[a][u]
        result[str(k)] = runs
    return result


def flags(ep):
    log = ep['rows']['live']['log']
    chains = [run for runs in ep['routes'].values() for run in runs if len(run)>=3]
    sources = [log[i] for run in chains for i in run[:-1]]
    return dict(route=bool(chains),return_route=any(r['witness'] is None for r in sources),
                refutation_route=any((r['split']>=.5)!=(r['witness'] is not None) for r in sources),
                broken=sum(r['witness'] is not None for r in log[1:]))
