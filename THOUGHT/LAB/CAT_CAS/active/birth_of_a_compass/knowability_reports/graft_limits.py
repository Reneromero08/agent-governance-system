"""Check action legality, all projection families and the two causal requirements.

FRAME: readout
OFF-FRAME: bounded discovery in finite anonymous production networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_graft.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separating learned applicability from physical access
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter
import json
from audit_graft import GROUPS, MODES, ROOT, world


def accessible(stock,cards,drop=None):
    # Forward chaining by a queue of individual deliveries.
    waiting = {}
    counts = {}
    for j,(a,b,x,t) in enumerate(cards):
        if t < 0 or j == drop:
            continue
        counts[j] = 2
        for h in (a,b):
            waiting.setdefault(h,[]).append(j)
    seen = set()
    queue = list(stock)
    while queue:
        h = queue.pop()
        if h in seen:
            continue
        seen.add(h)
        for j in waiting.get(h,[]):
            counts[j] -= 1
            if not counts[j]:
                queue.append(cards[j][-1])
    return seen


def replay(stock,cards,actions,cap):
    owned = set(stock)
    assert len(actions) == len(set(actions)) <= cap
    costs = 0
    for step,j in enumerate(actions):
        costs += sum(a in owned and b in owned for a,b,_,_ in cards)-step
        a,b,_,t = cards[j]
        assert a in owned and b in owned
        if t >= 0:
            owned.add(t)
    if len(actions)<cap:
        assert sum(a in owned and b in owned for a,b,_,_ in cards)==len(actions)
    return owned-stock,costs


def verify_models(stock,cards,result):
    masks = set(range(512))
    seen = [set(),set()]
    last = {0}
    owned = set(stock)
    for (j,t,new,rev),models in zip(result['trace'],result['models'],strict=True):
        _,_,x,real = cards[j]
        assert t==real and new==(t>=0 and t not in owned)
        if t>=0:
            owned.add(t)
        y = int(t>=0)
        seen[y].add(x)
        masks = {m for m in masks if all((x&m)!=(z&m) for z in seen[1-y])}
        minimal = {m for m in masks if all((m ^ (1<<k)) not in masks
                                           for k in range(9) if (m>>k)&1)}
        assert len(models)==len(minimal) and set(models)==minimal
        assert rev==bool(last-minimal)
        last = minimal


def longest(edges):
    best = {}
    for a,b in sorted(edges):
        choice = best.get(a,[a])+[b]
        if len(choice)>len(best.get(b,[])):
            best[b] = choice
    return max(best.values(),key=len,default=[])


def links(event,stock,cards):
    live = event['live']
    trace = live['trace']
    actions = [r[0] for r in trace]
    found = {t for j,t,new,rev in trace if new}
    edges = {label:[] for label in ('used','physical','policy','strict')}
    counts = Counter()
    assert [c['i'] for c in event['cuts']]==[i for i,s in enumerate(trace) if s[2]]
    for cut in event['cuts']:
        i = cut['i']
        j,t,new,rev = trace[i]
        alt = cut['actions']
        assert alt[:i+1]==actions[:i+1]
        acquired,cost = replay(stock,cards,alt,event['n']//2)
        assert cost==cut['inspections'] and sorted(found-acquired)==cut['missing']
        delta = len(found)-len(acquired)
        changed = alt[i+1:i+2] != actions[i+1:i+2]
        assert delta==cut['delta'] and changed==cut['changed']
        reach = accessible(stock,cards,j)
        assert sorted(reach)==cut['reachable']
        counts.update(cuts=1,revision=rev,changed=int(changed),loss=int(delta>0),
                      gain=int(delta<0),replay_calls=len(alt),replay_inspections=cost)
        for k in range(i+1,len(trace)):
            h,u,added,_ = trace[k]
            if not added or t not in cards[h][:2]:
                continue
            physical = u not in reach
            policy = rev and changed and delta>0 and u not in acquired
            edges['used'].append((i,k))
            if physical:
                edges['physical'].append((i,k))
            if policy:
                edges['policy'].append((i,k))
                if physical:
                    edges['strict'].append((i,k))
    return counts,edges


def main():
    assert __debug__
    events = list(map(json.loads,(ROOT/'graft_stream.jsonl').read_text().splitlines()))
    assert [e['seed'] for e in events]==[s+i for s,_,_ in GROUPS for i in range(8)]
    counts = Counter()
    wins = {}
    for e in events:
        _,n,axes = GROUPS[(e['seed']-994101)//100]
        assert n==e['n']
        stock,cards = world(e['seed'],n,axes)
        possible = accessible(stock,cards)-stock
        assert len(possible)==e['possible']
        counts.update(possible=len(possible),unreachable=n-len(stock)-len(possible))
        for m in MODES:
            out = e[m]
            actions = [r[0] for r in out['trace']]
            got,views = replay(stock,cards,actions,n//2)
            assert out['found']==len(got) and got<=possible and views==out['inspections']
            counts.update({m:len(got),m+'_paid':len(actions),m+'_views':views})
            if m in ('live','cold','neg'):
                verify_models(stock,cards,out)
        assert e['neg']['trace']==e['live']['trace']
        stats,edges = links(e,stock,cards)
        counts.update(stats)
        for kind,pairs in edges.items():
            path = longest(pairs)
            counts.update({kind:len(pairs),kind+'_boards':int(bool(pairs))})
            if len(path)>len(wins.get(kind,([],))[0]):
                wins[kind] = path,e['seed']
        if edges['strict']:
            print(e['seed'],edges['strict'])
    print('longest paths by trial index',wins)
    print(dict(counts))
    print('maximum serialized bytes',{m:max(e[m]['bytes'] for e in events) for m in MODES})


if __name__ == '__main__':
    main()
