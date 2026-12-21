"""Reconstruct least forced identifications, then build honest rival machines.

FRAME: readout
OFF-FRAME: complete prediction from anonymous machine checkpoints
CARRIER: catalytic_tape
REPRO: python3 -B audit_rivet.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving the cost of certifying a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software services with a supplied checkpoint comparator
"""
from collections import Counter
from itertools import combinations,product


def evaluate(sig,term,step):
    stack = []
    for f in reversed(term):
        args = tuple(stack.pop() for _ in range(sig[f]))
        stack.append(step(f,args))
    result, = stack
    return result


def compile_terms(sig,words):
    ids = {}
    def add(f,args):
        return ids.setdefault((f,args),len(ids))
    index = {w:evaluate(sig,w,add) for w in words}
    return list(ids),index


def close(nodes,links):
    parent = list(range(len(nodes)))
    def root(i):
        while i!=parent[i]:
            i = parent[i]
        return i

    def join(i,j):
        a,b = root(i),root(j)
        if a==b:
            return False
        parent[max(a,b)] = min(a,b)
        return True

    for i,j in links:
        join(i,j)
    while True:
        changed = False
        table = {}
        for v,(f,args) in enumerate(nodes):
            key = f,tuple(map(root,args))
            if key in table:
                changed |= join(v,table[key])
            else:
                table[key] = root(v)
        if not changed:
            break
    classes = list(map(root,range(len(nodes))))
    assert len(table)-len(set(classes))<=len(links)
    return classes,table


def receipts(sig,log):
    words = sorted({bytes.fromhex(t) for row in log for t in row[:-1]},key=lambda w:(len(w),w))
    nodes,index = compile_terms(sig,words)
    labels,yes,no = [],[],[]
    for row in log:
        ids = [index[bytes.fromhex(t)] for t in row[:-1]]
        if len(ids)==1:
            labels.append((ids[0],row[-1]))
        else:
            (yes if row[-1] else no).append(tuple(ids))
    return nodes,labels,yes,no


def prove(sig,nodes,labels,yes,no,expect):
    ids,edges = close(nodes,yes)
    reps = {}
    for v,(f,args) in enumerate(nodes):
        word = bytes([f])+b''.join(reps[ids[a]] for a in args)
        reps.setdefault(ids[v],word)
    lamp = {}
    for i,y in labels:
        s = ids[i]
        assert lamp.setdefault(s,y)==y
    assert all(ids[i]!=ids[j] for i,j in no)
    n = len(reps)
    missing = next(((f,args) for f,k in enumerate(sig)
                    for args in product(reps,repeat=k) if (f,args) not in edges),None)
    blank = next((s for s in reps if s not in lamp),None)
    if missing is None and blank is None:
        assert n==expect and len(yes)>=sum(n**k for k in sig)-n
        return None
    assert expect is None
    if missing is not None:
        f,args = missing
        witness = bytes([f])+b''.join(reps[i] for i in args)
    else:
        witness = reps[blank]
    for y in (0,1):
        def output(i):
            return y if i==-1 or (missing is None and i==blank) else lamp.get(i,0)
        def step(f,args):
            return edges.get((f,args),-1)
        states = []
        for f,args in nodes:
            states.append(step(f,tuple(states[i] for i in args)))
        assert states==ids
        assert all(output(states[i])==b for i,b in labels)
        assert all(states[i]==states[j] for i,j in yes)
        assert all(states[i]!=states[j] for i,j in no)
        assert output(evaluate(sig,witness,step))==y
    return witness.hex()


def census():
    # Add all terms as syntactic nodes, initially without labels.
    sig = (0,1,2)
    words = [b'\x00']
    for _ in range(2):
        words = [bytes([f])+b''.join(a) for f,k in enumerate(sig)
                 for a in product(words,repeat=k)]
    nodes,_ = compile_terms(sig,words)
    pairs = list(combinations(range(len(nodes)),2))
    counts = Counter()
    for r in range(4):
        for links in combinations(pairs,r):
            ids,table = close(nodes,links)
            n = len(set(ids))
            if len(table)==1+n+n*n:
                assert r>=1+n*n
                counts['closed'] += 1
            counts['total'] += 1
    # One long equality collapses the two successors by determinism.
    chain = [(0,())]+[(1,(i,)) for i in range(18)]
    classes,closed = close(chain,[(0,17)])
    assert classes[1]==classes[18] and len(closed)==18 and len(set(classes))==17
    return dict(counts)


def verify(model,sig,step,lamp):
    # Check true labels, all edges, reachability and intrinsic shortest
    # context depths independently of the construction order.
    states = [evaluate(sig,bytes.fromhex(w),step) for w in model['reps']]
    assert len(set(states))==len(states)
    n = len(states)
    assert list(map(lamp,states))==model['labels']
    trans = {(f,tuple(args)):z for f,args,z in model['table']}
    assert len(trans)==len(model['table'])==sum(n**k for k in sig)
    for f,k in enumerate(sig):
        for args in product(range(n),repeat=k):
            assert step(f,tuple(states[i] for i in args))==states[trans[f,args]]
    colors = model['labels']
    stages,history = [],[]
    while True:
        history.append(colors)
        stages.append(len(set(colors)))
        profiles = {}
        new = []
        for i in range(n):
            key = [colors[i]]
            for f,k in enumerate(sig):
                for side in range(k):
                    for other in product(range(n),repeat=k-1):
                        a = other[:side]+(i,)+other[side:]
                        key.append(colors[trans[f,a]])
            new.append(profiles.setdefault(tuple(key),len(profiles)))
        if len(profiles)==stages[-1]:
            return stages,history
        colors = new
