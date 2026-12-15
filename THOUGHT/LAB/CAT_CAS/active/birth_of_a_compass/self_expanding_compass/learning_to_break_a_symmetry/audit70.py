"""Audit sealed answers with raw rotated words and no reader or scoring imports.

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
from hashlib import sha256
from pathlib import Path
from itertools import combinations
import json
import sys

import numpy as np
from rig70 import series,WIDTHS,COUNT
from tally69 import records


def load(name):
    root = Path(__file__).resolve().parent
    raw = (root/(name+".holo")).read_bytes()
    digest = sha256(raw).hexdigest()
    assert (root/(name+".sha256")).read_text().strip()==digest
    return json.loads(raw)["geometry"]["coordinates"],digest


def opened():
    w,i = load("weights70")
    d,j = load("decisions70")
    r,_ = load("results70")
    assert i==d["weights"]==r["weights"] and j==r["decisions"] and d["inputs"]==w["inputs"]
    _,rows = records()
    tables = [bytes.fromhex(b["arms"]["student"]["prediction"]) for a,b,c in rows]
    cases = list(zip(series(tables),d["rows"],r["rows"],strict=True))
    assert len(cases)==231
    return w,rows,cases


def absolute(task,answer):
    # Base-4 absolute words. Keep all four drifts distinct. Build every
    # single-coordinate replacement, without anchor normalization.
    mask = answer["obs"].get("mask",0)
    path = answer.get("plan",answer["obs"]["old"])["actions"]
    matrix = []
    for x,b in zip(task["x"],task["bus"],strict=True):
        y = x.copy()
        change = 2*sum(j=="1" for j in bin(b&mask))
        for flag,a,c,e in path:
            idx = x[a]*16+x[c]*4+x[e]
            y.append((task["t"][idx]+flag*change)%4)
        matrix.append(y)
    z = np.array(matrix,dtype=np.int64)
    full = (z[:,None,:]+np.arange(4)[None,:,None])%4
    p = 4**np.arange(z.shape[1],dtype=np.int64)
    packed = full@p
    codes = [packed]
    for k,scale in enumerate(p):
        for a in range(1,4):
            v = full[:,:,k]
            codes.append(packed+scale*((v+a)%4-v))
    allwords = np.stack(codes).ravel()
    return int(len(np.unique(allwords))==len(allwords)),len(allwords)


def candidates(task,o):
    # POST-SCORE ONLY. Solve for the entire affine space by intersecting
    # linear constraints one at a time. No search over 2^d configurations.
    space = [1<<j for j in range(task["width"])]
    offset = 0
    for i,j,s in o["walls"]:
        row = task["bus"][i]^task["bus"][j]
        odd = lambda v:(v&row).bit_count()&1
        pivot = next((v for v in space if odd(v)),None)
        if pivot is None:
            if not odd(offset):
                return set()
            continue
        if not odd(offset):
            offset ^= pivot
        space = [v^pivot if odd(v) else v for v in space if v!=pivot]
    assert len(space)<=16
    out = {offset}
    for v in space:
        out |= {u^v for u in out}
    return out


def analyze(cases,width=None):
    fixed,shapes,methods = Counter(),Counter(),Counter()
    solutions = []
    spent = Counter()
    for task,row,grade in cases:
        o = row["obs"]
        ok = grade["student"]["ok"]
        oracle = grade["oracle"]
        if width:
            assert oracle["pairs"]==task["width"]==width and not grade["old"]["ok"]
        shapes[o["kind"],ok] += 1
        spent.update(old=grade["old"]["ok"],ok=ok,pairs=oracle["pairs"],
                     feasible=oracle["possible"],clean=ok*grade["student"]["events"],
                     rotated=ok*grade["student"]["rotated"],additions=o.get("additions",0))
        if o["kind"]=="keep":
            assert not row.get("pages") and "plan" not in row
            continue
        assert o["kind"] in ("write","conflict")
        masks = candidates(task,o)
        assert str(len(masks))==oracle["solutions"]
        fixed.update(masks)
        if ok:
            assert o["mask"] in masks
            solutions.append(masks)
            spent.update(composite=1-oracle["single"],lines=o["mask"].bit_count(),
                         pages=len(row["pages"]),contacts=len(row["plan"]["actions"]),
                         altered=sum(a[0] for a in row["plan"]["actions"]),
                         unique=int(len(masks)==1),restored=1)
        else:
            assert not masks or "plan" in row
            if not masks:
                spent.update(conflict=1,nontrivial=int(len(o["odd"])>1))
        for name,v in grade["rivals"].items():
            methods[name] += v["result"]["ok"]
    best = fixed.most_common(1)
    disjoint = sum(a.isdisjoint(b) for a,b in combinations(solutions,2))
    print(width or "archive",dict(shapes),dict(spent))
    print("rivals on old failures",dict(methods),"fixed upper",best,"incompatible",disjoint)
    return spent,disjoint


def check():
    weights,archive,cases = opened()
    print("pages",len(weights["stream"]),"traffic",weights["charges"])
    attempts,wins,rotated = 0,0,0
    for j,(task,row,score) in enumerate(cases):
        assert row["public"]==sha256(json.dumps(task,sort_keys=True).encode()).hexdigest()
        ok,n = absolute(task,row)
        rotated += n
        assert (ok,n)==(score["student"]["ok"],score["student"]["rotated"])
        if j>=96:
            continue
        a,b,r = archive[j//2]
        before = b.get("transfer") if j%2 else b["arms"]["student"]
        if before:
            attempts += 1
            p = before["plan"]
            prev = row["obs"]["old"]
            assert p["ok"]==prev["ok"] and prev["actions"]==[[0,*w] for w in p["actions"]]
            wins += p["ok"]
        if not score["old"]["ok"]:
            print("collision",j//2,"BC"[j%2],len(task["x"]),"reached",bool(before),
                  row["obs"].get("walls"),"mask",row["obs"].get("mask"),"solved",ok)
    print("prior attempted",attempts,"prior wins",wins,"absolute histories including decoys",rotated)
    assert (attempts,wins)==(92,86)
    aa,_ = analyze(cases[:96])
    good = aa["ok"]==96
    possible,solved = 0,0
    for i,d in enumerate(WIDTHS):
        fresh = cases[96+i*COUNT:96+(i+1)*COUNT]
        stats,different = analyze(fresh,d)
        possible += stats["feasible"]
        solved += stats["ok"]
        good &= bool(stats["composite"] and stats["conflict"] and different)
    flags = [(r["obs"]["kind"],g["student"]["ok"]) for t,r,g in cases[224:]]
    assert flags==[("open",0),("keep",1),("write",0),("write",1),("conflict",0),
                   ("conflict",0),("keep",1)]
    print("fresh",solved,possible,"gate",bool(good and 100*solved>=95*possible))


if __name__=="__main__":
    check()
