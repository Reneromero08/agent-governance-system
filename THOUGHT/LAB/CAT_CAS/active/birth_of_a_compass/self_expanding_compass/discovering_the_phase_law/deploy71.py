"""Design a single nonadaptive code for all possible rows and offsets.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from itertools import permutations
import json
import sys
import numpy as np

WIRES = np.array(list(permutations(range(8),3)))
SUPPORT = np.sort(WIRES,axis=1)


def prepare(panel):
    q = panel["q"]
    x = np.array(panel["x"],dtype=np.int16)
    assert x.shape[1]==8
    i,j = np.triu_indices(len(x),1)
    dif = (x[i]-x[j])%q
    debt = []
    # Raw response of a single row at distinct offsets differs at all
    # eight coordinates. For different rows, keep every risky offset.
    for s in range(q):
        need = 3-(dif!=s).sum(axis=1)
        keep = np.flatnonzero(need>0)
        debt.extend(zip(i[keep],j[keep],[s]*len(keep),need[keep]))
    a,b,c = WIRES.T
    values = np.asarray(panel["t"],dtype=np.int16)[(x[:,a]*q+x[:,b])*q+x[:,c]]
    return q,values,np.array(debt,dtype=np.int64).reshape(-1,4)


def design(p,channel):
    q,z,rows = p
    i,j,s,need = rows.copy().T
    old = (z[i]-z[j])%q!=s[:,None]
    shots = old
    if channel is not None:
        # c[t,d] is the only table used for planning. Collapse absolute
        # offsets only if they induce the same translation on every row.
        c = np.asarray(channel,dtype=np.int16)
        common = np.unique((np.roll(c,-1,axis=1)-c)%q).size==1
        layers = []
        for d in range(1 if common else q):
            layers.append(c[z[i],d]!=c[z[j],((d+s)%q)[:,None]])
        shots = np.concatenate((np.tile(old,(len(layers),1)),np.concatenate(layers)),axis=1)
        need = np.tile(need,len(layers))
    debt = [int(need.sum())]
    actions = []
    enabled = np.ones(len(WIRES),dtype=bool)
    for k in range(6):
        if not len(need):
            break
        must = need>=6-k
        free = np.tile(enabled,1+int(channel is not None))
        scores = np.where(free&shots[must].all(axis=0),shots.sum(axis=0),-1)
        winner = int(scores.argmax())
        if scores[winner]<=0:
            break
        mode,w = divmod(winner,len(WIRES))
        actions.append([mode,*WIRES[w].tolist()])
        enabled &= np.any(SUPPORT!=SUPPORT[w],axis=1)
        need -= shots[:,winner]
        shots,need = shots[need>0],need[need>0]
        debt.append(int(need.sum()))
    return dict(ok=int(not len(need)),actions=actions,debt=debt)


def table(grid,f):
    q = len(f)
    return [[out[f[u]] for u,out,raw in grid[t*q:t*q+q]] for t in range(q)]


def trial(data):
    if data.get("archive"):
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"learning_to_break_a_symmetry"))
        from reader70 import old_plan
        old = old_plan(dict(data["panel"],limit=6))
        if old["ok"]:
            return {k:old for k in data["arms"]}
    p = prepare(data["panel"])
    answers = {}
    cache = {}
    for key,record in data["arms"].items():
        if not record:
            answers[key] = dict(ok=0,actions=[],debt=[],refused=1)
            continue
        c = table(data["grid"],record)
        tag = tuple(map(tuple,c))
        if tag not in cache:
            cache[tag] = design(p,c)
        answers[key] = cache[tag]
    return answers


if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(trial(json.loads(line)),separators=(",",":")))
