"""Only the public row family, legal phase profiles and the inherited planner.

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
from collections import Counter
from itertools import permutations
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(1,str(Path(__file__).resolve().parent.parent/"learning_from_its_own_discoveries"))
from sensor69 import design,unresolved

WIRES = np.array(list(permutations(range(8),3)))
SUPPORT = np.sort(WIRES,axis=1)


def menu(task):
    x = np.array(task["x"],dtype=np.int16)
    a,b,c = WIRES.T
    vals = np.array(task["t"],dtype=np.int16)[16*x[:,a]+4*x[:,b]+x[:,c]]
    pairs = unresolved(x,True,3,Counter())
    return x,vals,pairs


def old_plan(task):
    panel = dict(sites=task["x"],base=task["x"],arity=3,rotate=True,distance=3,
                 limit=task["limit"])
    p = design(panel,task["t"])
    return dict(ok=p["ok"],debt=p["debt"],actions=[[0,*w] for w in p["actions"]])


def split(task,mask):
    # Each enabled line contributes a sign. Multiplication is parity.
    turns = [2*((b&mask).bit_count()%2) for b in task["bus"]]
    return np.array(turns,dtype=np.int16)[:,None]


def plan(task,extra=None,mask=None):
    x,old,pairs = menu(task)
    if extra is None:
        extra = (old+split(task,mask))%4
    vals = np.concatenate([old,extra],axis=1)
    enabled = np.ones(len(WIRES),dtype=bool)
    actions = []
    debt = [int(pairs[:,3].sum())]
    for step in range(task["limit"]):
        if not len(pairs):
            break
        i,j,k,need = pairs.T
        hits = (vals[i]-vals[j])%4!=k[:,None]
        # Do not waste a slot needed by every possible completion.
        last = need>=task["limit"]-step
        legal = np.tile(enabled,2)&hits[last].all(axis=0)
        scores = np.where(legal,hits.sum(axis=0),-1)
        best = int(scores.argmax())
        if scores[best]<=0:
            break
        mode,w = divmod(best,len(WIRES))
        actions.append([mode,*WIRES[w].tolist()])
        enabled &= np.any(SUPPORT!=SUPPORT[w],axis=1)
        need -= hits[:,best]
        pairs = pairs[need>0]
        debt.append(int(pairs[:,3].sum()))
    return dict(ok=int(not len(pairs)),actions=actions,debt=debt)


def collisions(task):
    # A positive witness, stronger than a failed constrained search.
    _,vals,pairs = menu(task)
    i,j,s,d = pairs[pairs[:,3]==3].T
    universal = ((vals[i]-vals[j])%4==s[:,None]).all(axis=1)
    return np.column_stack((i,j,s))[universal].tolist()


def observe(task):
    old = old_plan(task)
    if old["ok"]:
        return dict(kind="keep",old=old)
    walls = collisions(task)
    if not walls:
        return dict(kind="open",old=old)
    b = task["bus"]
    equations = [b[i]^b[j] for i,j,s in walls]
    answer = compile_sign(equations)
    return dict(kind="conflict" if "odd" in answer else "write",old=old,
                walls=walls,**answer)


def main():
    # No previous results, physical labels, seeds, case types or controls.
    phase = sys.argv[1]
    assert phase in ("observe","deploy")
    for line in sys.stdin:
        item = json.loads(line)
        if phase=="observe":
            out = observe(item)
        else:
            out = plan(item["task"],mask=item["mask"])
        print(json.dumps(out,separators=(",",":")),flush=True)


def compile_sign(rows):
    # Every exposed collision asks for odd parity. Track the entire
    # combination of source rows that led to each elimination.
    basis = {}
    impossible = []
    additions = 0
    for i,u in enumerate(rows):
        witness = 1<<i
        while u:
            col = u.bit_length()-1
            if col not in basis:
                basis[col] = u,witness
                break
            row,why = basis[col]
            u ^= row
            witness ^= why
            additions += 1
        if not u and witness.bit_count()%2 and not impossible:
            impossible = [k for k in range(i+1) if witness>>k&1]
    report = dict(rank=len(basis),additions=additions)
    if impossible:
        return dict(report,odd=impossible)
    mask = 0
    for col,(u,witness) in sorted(basis.items()):
        if ((u&mask).bit_count()^witness.bit_count())&1:
            mask |= 1<<col
    return dict(report,mask=mask)


if __name__=="__main__":
    main()
