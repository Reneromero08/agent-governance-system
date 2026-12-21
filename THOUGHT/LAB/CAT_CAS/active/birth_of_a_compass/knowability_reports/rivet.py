"""Saturate reachable operations and compile disagreements into experiments.

FRAME: readout
OFF-FRAME: complete prediction from anonymous machine checkpoints
CARRIER: catalytic_tape
REPRO: python3 -B audit_rivet.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving the cost of certifying a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software services with a supplied checkpoint comparator
"""
from collections import deque
from itertools import product


def plug(term,program,reps):
    for f,side,j in program:
        other = b'' if j<0 else reps[j]
        term = bytes([f])+(term+other if side==0 else other+term)
    return term


def arrows(table,n):
    # Indexed by single-hole contexts. Undefined transitions stay absent.
    moves = {}
    for (f,args),z in table.items():
        for side in range(len(args)):
            j = -1 if len(args)==1 else args[1-side]
            moves.setdefault((f,side,j),{})[args[side]] = z
    return moves


def distinguish(moves,labels,cap=None):
    # Breadth-first in context depth, only on the current partial catalogue.
    known = {(i,j):() for i,x in enumerate(labels) for j,y in enumerate(labels)
             if i<j and x!=y}
    pending = [(i,j) for i in range(len(labels)) for j in range(i)
               if labels[i]==labels[j]]
    depth = 0
    while pending and (cap is None or depth<cap):
        new = {}
        for move,t in moves.items():
            for i,j in pending:
                if i not in t or j not in t or (j,i) in new:
                    continue
                tail = known.get((min(t[i],t[j]),max(t[i],t[j])))
                if tail is not None:
                    new[j,i] = (move,)+tail
        if not new:
            break
        known.update(new)
        pending = [(i,j) for i,j in pending if (j,i) not in new]
        depth += 1
    return known


def choose(moves,labels,reps,choices,legacy,cap):
    programs = set(distinguish(moves,labels,cap).values()) | legacy
    def predict(s,test):
        for move in test:
            s = moves.get(move,{}).get(s)
            if s is None:
                return None
        return labels[s]
    best = None
    for test in sorted(programs):
        if not test or any(j>=len(reps) for _,_,j in test):
            continue
        pred = {s:predict(s,test) for s in choices}
        floor = min(sum(y==v for y in pred.values()) for v in (0,1))
        if floor<2:
            continue
        score = (-floor,len(plug(b'',test,reps)),test not in legacy,test)
        if best is None or score<best[0]:
            best = score,pred
    return None if best is None else (best[0][-1],best[1])


def acquire(sig,bit,same,bank,mode):
    assert max(sig)<=2
    legacy = {tuple(map(tuple,p)) for p in bank} if mode=='live' else set()
    reps,labels,table,cache = [],[],{},{}
    agenda = deque((f,()) for f,k in enumerate(sig) if not k)
    selected,trace = set(),[]
    hits = 0

    def read(term):
        nonlocal hits
        if term in cache:
            hits += 1
        else:
            cache[term] = bit(term)
        return cache[term]

    while agenda:
        f,args = agenda.popleft()
        term = bytes([f])+b''.join(reps[i] for i in args)
        y = read(term)
        choices = [i for i,label in enumerate(labels) if y==label]
        initial = len(choices)
        tests = []
        while len(choices)>=4 and mode!='direct':
            decision = choose(arrows(table,len(reps)),labels,reps,choices,legacy,
                              1 if mode=='one' else None)
            if decision is None:
                break
            program,pred = decision
            selected.add(program)
            v = read(plug(term,program,reps))
            old = len(choices)
            choices = [i for i in choices if pred[i] in (None,v)]
            tests.append([program,v,old-len(choices),program in legacy])
        for target in choices:
            if same(term,reps[target]):
                break
        else:
            target = len(reps)
            assert target<128
            reps.append(term)
            labels.append(y)
            for op,k in enumerate(sig):
                if k:
                    agenda.extend((op,a) for a in product(range(target+1),repeat=k)
                                  if max(a)==target)
        table[f,args] = target
        trace.append([f,args,target,initial,tests])
    model = dict(reps=[w.hex() for w in reps],labels=labels,
                 table=[[f,a,z] for (f,a),z in table.items()])
    return model,sorted(legacy|selected),trace,hits
