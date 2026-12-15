"""Isolated reader. Its only access to a physical law is a paid query.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
from pathlib import Path
import json
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from induce69 import library,trace,teach,POLICIES
from sensor69 import design


def say(**v):
    print(json.dumps(v,separators=(",",":")),flush=True)


def ask(j):
    say(ask=j)
    return int(input())


def read_program(words,base,tables,ids):
    if len(words)==1:
        return base[words[0]]
    a,b = words
    return tables[ids[a,b]]


def solve(msg,base,tables,ids):
    panel = msg["task"]
    memory = msg["memory"]
    arm = msg["arm"]
    new = panel["arity"]==3
    p = tables if new else base
    # An adequate public instrument does not require learning a law.
    status = design(panel,None)
    if status["ok"]:
        return dict(skip=1,plan=status)
    if arm=="deploy":
        y = read_program(memory,base,tables,ids)
        return dict(skip=0,plan=design(panel,y),prediction=bytes(y).hex())
    if arm=="repeat":
        # Try to reuse the old function literally on the first two pins.
        y = np.repeat(base[memory[0]],4)
        return dict(skip=0,plan=design(panel,y),prediction=bytes(y).hex())
    prior = np.unique(ids[memory[0]]) if memory and new else []
    mode = POLICIES[memory[1]] if arm=="student" and memory else arm
    if mode=="student":
        mode = "uniform"
    t = trace(p,prior,mode,msg["budget"],ask)
    result = dict(skip=0,trial=t,initial=status,mode=mode)
    if t["law"] is None:
        return result
    leaf = t["law"]
    y = p[leaf]
    if new:
        # Prefer an explanation expressed with the stored operation,
        # but never eliminate a possible physical law using memory.
        if memory and leaf in prior:
            i = memory[0]
            j = int(np.flatnonzero(ids[i]==leaf)[0])
        else:
            i,j = map(int,np.argwhere(ids==leaf)[0])
        words = [i,j]
    else:
        words = [leaf]
    assert np.array_equal(read_program(words,base,tables,ids),y)
    plan = design(panel,y)
    result.update(words=words,plan=plan,prediction=bytes(y).hex())
    if plan["ok"] and not new:
        result["lesson"] = teach(tables,ids[leaf])
    if arm=="student" and new:
        result["fixed"] = design(panel,y,True)
    return result


def main():
    # Compile the public grammar once. Each disposable child reads its
    # own request, so the next child cannot inherit a prior dialogue.
    deck = library(json.loads(input()))
    say(counts=[list(x.shape) for x in deck])
    while input()=="begin":
        pid = os.fork()
        if pid==0:
            say(ready=1)
            say(done=solve(json.loads(input()),*deck))
            return
        _,status = os.waitpid(pid,0)
        if status:
            raise RuntimeError(status)


if __name__=="__main__":
    main()
