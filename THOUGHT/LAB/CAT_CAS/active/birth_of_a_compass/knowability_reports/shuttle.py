"""Synthesize a register language using counterexamples to local equivalence.

FRAME: readout
OFF-FRAME: finite opaque operations and one writable register
CARRIER: catalytic_tape
REPRO: python3 -B audit_shuttle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing reusable updates from conflicting histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import deque
from itertools import product


class Bound(Exception):
    pass


def grow(zones, n, step, work):
    """One representative word per vector of outcomes on the sampled rows."""
    initial = bytes(row[0] for row in zones)
    wanted = bytes(row[1] for row in zones)
    if initial == wanted:
        return []
    queue = deque([initial])
    links = {initial:None}
    for_pop = [(a,b,tuple((x[a],x[b]) for _,_,x in zones))
               for a,b in product(range(n),repeat=2)]
    while queue:
        old = queue.popleft()
        for a,b,params in for_pop:
            if work['transitions']>=2000000:
                raise Bound
            work['transitions'] += 1
            new = bytes(step[z,u,v] for z,(u,v) in zip(old,params))
            if new in links:
                continue
            if len(links)>=50000:
                raise Bound
            links[new] = old,[a,b]
            work['peak'] = max(work['peak'],len(links))
            if new == wanted:
                path = []
                while links[new] is not None:
                    new,pair = links[new]
                    path.append(pair)
                return path[::-1]
            queue.append(new)
    work['exhausted'] = len(links)
    return None


def obligation(f,q,k,i,extra,bank,remember):
    actions = {}
    for root in f:
        rest = [root[j] for j in range(3) if j!=k]
        actions[root[k],*rest] = f[root]
    seen = {}
    rows = []
    work = dict(peak=1,transitions=0,checks=0)
    record = dict(k=k,i=i,extra=extra,work=work,examples=[])
    for v in f:
        for a,b in product(range(q),repeat=2):
            root = list(v)
            root[i] = actions[v[i],a,b]
            params = (a,b) if extra is None else (a,b,v[extra])
            key = f[v],params
            target = f[tuple(root)]
            if key in seen:
                z = seen[key]
                if rows[z][1]!=target:
                    return dict(record,status='collision',pair=[rows[z][3],list(v)+[a,b]])
            else:
                seen[key] = len(rows)
                rows.append((f[v],target,params,list(v)+[a,b]))

    def counterexample(word):
        for start,goal,x,witness in rows:
            y = start
            work['checks'] += 1
            for a,b in word:
                y = actions[y,x[a],x[b]]
            if y!=goal:
                return start,goal,x,witness
        return None

    key = str(2+int(extra is not None))
    for word in bank.get(key,[]):
        if counterexample(word) is None:
            return dict(record,status='ok',word=word,reuse=True)
    samples = []
    word = []
    while True:
        bad = counterexample(word)
        if bad is None:
            if remember:
                bank.setdefault(key,[]).append(word)
            return dict(record,status='ok',word=word,reuse=False)
        samples.append(bad[:3])
        record['examples'].append(bad[3])
        try:
            word = grow(samples,int(key),actions,work)
        except Bound:
            return dict(record,status='cap')
        if word is None:
            return dict(record,status='exhaustion')


def infer(f,q,bank,remember=True,expose=True):
    log = []
    for k in range(3):
        sides = [j for j in range(3) if j!=k]
        free = {}
        for i in sides:
            r = obligation(f,q,k,i,None,bank,remember)
            log.append(r)
            if r['status']=='ok':
                free[i] = r
        for i in sides:
            if i not in free:
                continue
            j = 3-k-i
            other = free.get(j)
            if other is None and expose:
                other = obligation(f,q,k,j,i,bank,remember)
                log.append(other)
            if other is not None and other['status']=='ok':
                return dict(log=log,cert=[free[i],other])
    return dict(log=log,cert=None)


def compile_tree(expr,cert):
    if isinstance(expr,int):
        return expr,[]
    k = cert[0]['k']
    children = [compile_tree(e,cert) for e in expr]
    base = [b for b,_ in children]
    out = children[k][1]
    out.append([base[i] for i in range(3) if i!=k])
    if len(out)>1000000:
        raise Bound
    # Restore the stripped children in reverse order. Only parameters
    # that are still raw at that step are passed to the learned rule.
    for rule in reversed(cert):
        for pair in children[rule['i']][1]:
            signals = pair if rule['extra'] is None else pair+[base[rule['extra']]]
            if len(out)+len(rule['word'])>1000000:
                raise Bound
            out.extend([signals[a],signals[b]] for a,b in rule['word'])
    return base[k],out
