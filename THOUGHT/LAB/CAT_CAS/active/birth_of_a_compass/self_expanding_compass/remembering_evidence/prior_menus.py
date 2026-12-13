"""Read calibration history and build candidate phase products without task outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, retain a learned family and seek a decisive earlier or constructed trial
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from random import Random
import json
import sys

ROOT = Path(__file__).resolve().parent
OLDER = ROOT.parent/"value_of_a_trial"
sys.path.insert(0,str(OLDER))
from trial_worlds import ALL,TAPS,Device,installation
from evidence_value import (archive,check,digest,fastmenu,features,ident,initial,
                            inspect,release,syntax,update)
from policy_value import restart
from panels_inquiry import ODD,draw
from worlds import distract
from meter_inquiry import acquire

PARENT = "20810288f167bd2cdb8392f1699559f93cbab5b0dfc47477d5bf0c1c6bd90b00"


def subset(w,indices):
    return replace(w,decks=tuple(w.decks[j] for j in indices),
                   prices=tuple(w.prices[j] for j in indices))


def project(catalogue):
    decks = []
    for k,m,p,col in catalogue["questions"]:
        if p!=1:
            continue
        check(set(col)=={-128,128},"Wrong signal")
        decks.append(tuple(ODD[m] if v<0 else ODD[m]^ALL for v in col))
    return Device(tuple(decks),(1,)*len(decks),tuple(map(tuple,catalogue["roles"])),2)


def recorded(parent):
    """Visit only training subtrees, with no access to validation or test logs."""
    def find(obj,path):
        if isinstance(obj,dict):
            if {"roles","questions","budget"}<=set(obj):
                yield path,project(obj)
            else:
                for k,v in sorted(obj.items()):
                    if k not in {"validation","later","weights","native","tests","controls"}:
                        yield from find(v,path+[k])
        if isinstance(obj,list):
            for j,v in enumerate(obj):
                yield from find(v,path+[j])
    payload = parent
    for depth in range(1,20):
        raw = payload.get("parent",payload.get("source"))
        if not isinstance(raw,str) or not raw.startswith("{"):
            break
        envelope = json.loads(raw)
        fields = envelope.get("geometry",{}).get("coordinates",{})
        if not isinstance(fields,dict):
            break
        payload = fields.get("data",fields.get("body",fields))
        if not isinstance(payload,dict):
            break
        for key in ("proof","events","training","diagnosis"):
            yield from find(payload.get(key),[depth,envelope["evolution"]["operator_id"],key])


@lru_cache(None)
def start():
    parent,program = restart(PARENT)
    check(parent["kept"],"Previous policy missing")
    state = initial()
    trace,recent = [],[]
    for row in parent["development"]:
        for t,block in enumerate(row["purchases"]):
            for k,receipt in enumerate(block):
                w = installation(row["seed"]+8*t+k,row["n"])
                check(ident(vars(w))==receipt["world"],"Wrong training input")
                recent.append(w)
                state = update(state,inspect(w),receipt["won"])
        trace.append(list(state))
    check(not state[0] and state[1] and len(recent)==384,"Unexpected remaining family")
    return program,state,recent,trace


def earlier():
    parent,_ = restart(PARENT)
    return list(recorded(parent))


def compose(w,i,j):
    """Multiply response signs on aligned rows. Never read a role or label."""
    q = fastmenu(w).questions
    u,v = q[i][3],q[j][3]
    mask = ODD[q[i][1]]
    col = tuple(mask if x*y<0 else ALL^mask for x,y in zip(u,v,strict=True))
    if len(set(col))==1:
        return None
    return replace(w,decks=w.decks+(col,),prices=w.prices+(1,))


def confirm(w,i,j):
    z = compose(w,i,j)
    menu = fastmenu(z)
    rng = Random(f"{ident(vars(w))}-{i}-{j}")
    rows = []
    for k in range(len(w.roles)):
        paid = [acquire(z.decks[a][k],menu.questions[a][1],rng.getrandbits(128))
                for a in (i,j,-1)]
        check(paid[0][0]*paid[1][0]==128*paid[2][0],"Incorrect physical product")
        rows.append(paid)
    return dict(rows=len(rows),inputs=2*len(rows),checks=len(rows),receipts=ident(rows))


def rotation(w,r):
    indices = list(range(len(w.decks)))
    return subset(w,indices[r:]+indices[:r])


def reconstructed(which,action,old=()):
    if which=="recall":
        return old[action[0]][1]
    k,i,j,r = action
    return rotation(compose(start()[2][k],i,j),r)


def proposals(which,old=()):
    if which=="recall":
        for k,(_,w) in enumerate(old):
            yield (k,),w,1
        return
    for k,w in enumerate(start()[2]):
        for i,j in combinations(range(len(w.decks)),2):
            probe = compose(w,i,j)
            if probe is not None:
                # Votes and all ranking features are invariant under
                # rotations. The planner outcome need not be.
                yield (k,i,j,0),probe,len(probe.decks)


def tests():
    styles = ("context","row","mixed","paired")
    for level,n in enumerate((8,16,32)):
        for i in range(64):
            yield level,installation(831000000+1000*level+i,n,styles[i%4],4)
    for stage in (1,2):
        for i in range(64):
            yield stage+2,draw(stage,832000000+1000*(stage-1)+i)
    for i in range(64):
        source = distract(832002000+i,6)
        yield 5,subset(source,[j for j,p in enumerate(source.prices) if p==1])
    for level,n in enumerate((8,16,32)):
        for i in range(64):
            seed = 833000000+1000*level+i
            w = installation(seed,n,"paired",4)
            rng = Random(seed+99208)
            mask = rng.choice(TAPS)
            col = [0]*len(w.roles)
            for g in range(n):
                ix = [k for k,z in enumerate(w.roles) if z[0]==g]
                rng.shuffle(ix)
                for j,k in enumerate(ix):
                    col[k] = mask if j%2 else mask^ALL
            yield 6+level,replace(w,decks=w.decks+(tuple(col),),prices=w.prices+(1,))
    for level,n in enumerate((8,16,32)):
        for i in range(16):
            yield 9+level,installation(834000000+1000*level+i,n,"incomplete",4)
