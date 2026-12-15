"""Independent witness checks, column-space oracle and complete channel replay.

FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register
"""
from collections import defaultdict
from itertools import combinations,permutations
from functools import reduce
from operator import xor
import numpy as np

from source70 import require
from chambers69 import index
from verify69 import channel
from controls70 import alternatives


def rank(columns):
    # Column space, opposite pivot order from the student's equation solver.
    pivots = {}
    for value in columns:
        while value:
            h = value & -value
            if h not in pivots:
                pivots[h] = value
                break
            value ^= pivots[h]
    return len(pivots)


def witness(task):
    x,t = task["x"],task["t"]
    groups = defaultdict(list)
    for i,row in enumerate(x):
        groups[tuple((u-row[0])%4 for u in row)].append(i)
    aliases = []
    for ids in groups.values():
        for i,j in combinations(ids,2):
            s = (x[i][0]-x[j][0])%4
            if all((t[index(x[i],w)]-t[index(x[j],w)])%4==s for w in permutations(range(8),3)):
                aliases.append([i,j,s])
    aliases.sort(key=lambda p:(p[2],p[0],p[1]))
    return aliases


def certify(task,obs):
    pairs = witness(task)
    require(obs.get("walls",[])==pairs,"wall set")
    b,n = task["bus"],task["width"]
    contrast = [b[i]^b[j] for i,j,_ in pairs]
    columns = [sum(((u>>k)&1)<<i for i,u in enumerate(contrast)) for k in range(n)]
    target = (1<<len(pairs))-1
    r = rank(columns)
    valid = int(rank(columns+[target])==r)
    if pairs:
        require(r==obs["rank"],"rank")
        if valid:
            m = obs["mask"]
            require(obs["kind"]=="write" and 0<m<1<<n and
                    reduce(xor,[c for j,c in enumerate(columns) if m>>j&1],0)==target,"mask")
        else:
            z = obs["odd"]
            require(obs["kind"]=="conflict" and len(set(z))==len(z) and len(z)%2==1
                    and all(0<=j<len(pairs) for j in z)
                    and reduce(xor,[contrast[j] for j in z])==0,"obstruction")
    else:
        require(obs["kind"]==("keep" if obs["old"]["ok"] else "open"),"false rewrite")
    return dict(pairs=len(pairs),rank=r,possible=valid,single=int(target in columns),
                solutions=str((1<<(n-r))*valid))


def physical(task,plan,mask=None,name="reader"):
    seen = set()
    code = []
    for mode,*w in plan["actions"]:
        assert mode in (0,1) and len(w)==len(set(w))==3 and all(0<=u<8 for u in w)
        seen.add(tuple(sorted(w)))
    assert len(seen)==len(plan["actions"])<=task["limit"]
    for x,b in zip(task["x"],task["bus"],strict=True):
        row = x.copy()
        for mode,*w in plan["actions"]:
            y = task["t"][index(x,w)]
            if mode:
                if name in ("112","212"):
                    y = sum(int(v)*x[j] for v,j in zip(name,w,strict=True))
                else:
                    # Multiply signs, never call the learner's parity evaluator.
                    sign = 1
                    for k in range(task["width"]):
                        if (mask>>k)&(b>>k)&1:
                            sign = -sign
                    y += 1-sign
            row.append(y%4)
        code.append(row)
    receipt = channel(np.asarray(code,dtype=np.int16),True,True)
    require(receipt["ok"]==plan["ok"],"distance claim")
    return receipt


def grade(task,record,swapped):
    obs = record["obs"]
    oracle = certify(task,obs)
    old = physical(task,obs["old"])
    if "plan" in record:
        student = physical(task,record["plan"],obs["mask"])
    else:
        student = old
    rivals = {}
    if not old["ok"]:
        for name,m,p in alternatives(task,swapped):
            rivals[name] = dict(mask=m,plan=p,result=physical(task,p,m,name))
    return dict(oracle=oracle,old=old,student=student,rivals=rivals)
