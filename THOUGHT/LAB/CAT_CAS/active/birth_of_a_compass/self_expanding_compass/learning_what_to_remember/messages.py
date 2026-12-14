"""Pack action histories by an empirical veto. The controller sees a message and then a menu.

FRAME: bridge
CONSTRUCTION INPUTS: prior instructions, anonymized histories and paid binary feedback
VERIFICATION INPUTS: hidden partitions, unavailable labels and fresh menus after policy freeze
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from collections import Counter
from itertools import product
from random import Random
from evidence import check,ident
from veto import signature,compile_test


def order(rows,n,mode):
    if mode<3:
        take = (rows[0],max(rows,key=int.bit_count),min(rows,key=int.bit_count))[mode]
        return tuple(sorted(range(n),key=lambda a:-(take>>a&1)))
    totals = [sum(x>>j&1 for x in rows) for j in range(n)]
    return tuple(sorted(range(n),key=lambda j:-totals[j]))


def misses(rows,n,mode):
    wrong = 0
    for row in rows:
        lost = 0
        for a in order(rows,n,mode):
            if row>>a&1:
                wrong += lost
            else:
                lost += 1
    return wrong


def graph(rows,n,test):
    # Exact duplicates share observations regardless of the learned test.
    values = list(dict.fromkeys(rows))
    adj = [set() for _ in values]
    for i,x in enumerate(values):
        for j in range(i):
            mask = signature(x,values[j],(1<<n)-1)
            if test is None or not (test>>mask)&1:
                adj[i].add(j)
                adj[j].add(i)
    return values,adj


def arrange(values,adj,program):
    ordering,placement = program[:2]
    counts = list(map(int.bit_count,values))
    groups = []
    todo = set(range(len(values)))
    used = [set() for _ in values]
    while todo:
        def priority(i):
            return (0,counts[i],-counts[i],len(adj[i]),-len(adj[i]),
                    len(used[i])*(len(values)+1)+len(adj[i]))[ordering],-i
        j = max(todo,key=priority)
        todo.remove(j)
        def preference(g):
            gap = min((values[i]^values[j]).bit_count() for i in groups[g])
            return (0,len(groups[g]),-len(groups[g]),-gap)[placement],-g
        c = max((g for g in range(len(groups)) if g not in used[j]),
                key=preference,default=len(groups))
        if c==len(groups):
            groups.append([])
        groups[c].append(j)
        for i in adj[j]:
            used[i].add(c)
    return [[values[i] for i in group] for group in groups]


def train(veto,rule):
    # Synthesize an encoder and a decoder on paid artificial outcomes.
    test = compile_test(veto,rule)
    candidates = list(product(range(6),range(4),range(4)))
    costs = {p:[0,0] for p in candidates}
    stream = []
    for seed in range(24):
        rng = Random(88700+seed)
        n = 6+seed%5
        labels = [rng.getrandbits(n) for _ in range(n*2+5)]
        stream.append(labels)
        values,adj = graph(labels,n,test)
        for a,b in product(range(6),range(4)):
            sets = arrange(values,adj,(a,b))
            for c in range(4):
                costs[a,b,c][0] += sum(misses(g,n,c) for g in sets)
                costs[a,b,c][1] += len(sets)
    best = min(costs,key=lambda p:(costs[p],p))
    check(costs[best][0]==0,'Lossy merge')
    return list(best),dict(cases=len(stream),stream=ident(stream),costs=list(costs.items()),
                           trials=sum(len(row)*(6+i%5) for i,row in enumerate(stream)))


def policy(rows,n,veto,program,limit,mode='new'):
    check(len(rows) and limit>=1,'Bad budget')
    test = compile_test(veto,program[:3]) if mode=='new' else None
    values,adj = graph(rows,n,test)
    groups = arrange(values,adj,program[3:])
    if mode=='count':
        groups = [[x for x in values if x.bit_count()==w]
                  for w in sorted({v.bit_count() for v in values})]
    if mode=='blank':
        groups = [values]
    initial = len(groups)
    # The cap never authorizes an extra message. On overflow, retain large
    # groups, then attach each orphan to its nearest observed response.
    if initial>limit:
        groups.sort(key=lambda g:-sum(rows.count(t) for t in g))
        overflow = groups[limit:]
        groups = groups[:limit]
        for extra in overflow:
            def nearest(g):
                return min((x^y).bit_count() for x in extra for y in g)
            min(groups,key=nearest).extend(extra)
    bins = {x:i for i,g in enumerate(groups) for x in g}
    encode = [bins[x] for x in rows]
    ranks = [order([x for x in rows if bins[x]==i],n,program[-1]) for i in range(len(groups))]
    return dict(codes=encode,ranks=ranks,initial=initial,spilled=max(initial-limit,0),
                pairs=len(values)*(len(values)-1)//2)


def confirm(veto,program):
    stats = Counter()
    for seed in range(24):
        rng = Random(820411+seed)
        n = 7+seed%6
        rows = [rng.getrandbits(n) for _ in range(2*n)]
        for mode in ('new','old'):
            out = policy(rows,n,veto,program,len(rows),mode)
            stats[mode] += len(out['ranks'])
            for i,row in enumerate(rows):
                rank = out['ranks'][out['codes'][i]]
                bits = [(row>>j)&1 for j in rank]
                check(bits==sorted(bits,reverse=True),'Validation reversal')
    check(stats['new']<stats['old'],'No saving')
    return dict(stats)
