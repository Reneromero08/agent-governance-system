"""Infer intervention shapes and their outcome directions from sealed development history.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the experiment and the interpretation of a port response from archived evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter,defaultdict
from functools import lru_cache
from math import gcd
from pathlib import Path
from random import Random
import json
import sys

ROOT = Path(__file__).resolve().parent
OLDER = ROOT.parent/"question_width"
sys.path.insert(0,str(OLDER))
from width_memory import reopen
from width_source import ALL,TAPS,Device,check,digest,ident,inputs,locked,scaled,start
from policy_width import choose
from challenge import propose,rewire
from remember_policy import parent as archive

PARENT = "a058b9db57d2323734dfffc8266cd488522e2e85b970594098d2aebca18fed45"


@lru_cache(None)
def prior():
    return reopen(PARENT)


def clean(words):
    seen = set()
    keep = []
    for col in words:
        cut = bytes(x^col[0] for x in col)
        if cut not in seen and any(cut):
            seen.add(cut)
            keep.append(col)
    return keep


def pure(w,col):
    values = {}
    for name,value in zip(w.roles,col,strict=True):
        if values.setdefault(name,value)!=value:
            return False
    return True


@lru_cache(4096)
def canonical(hist,width):
    scale = gcd(*(count for pattern,count in hist))
    return min(tuple(sorted((tuple(sorted(x^mask for x in pattern)),count//scale)
                            for pattern,count in hist)) for mask in range(1<<width))


def signature(w,cols):
    # All training columns here are deterministic within a cell and
    # the cells have equal replication. Reject anything outside this
    # representation instead of silently discarding discrepancies.
    if not all(pure(w,c) for c in cols):
        return None
    check(len(set(Counter(w.roles).values()))==1,"Unequal replication")
    blocks = defaultdict(dict)
    for i,(g,y) in enumerate(w.roles):
        blocks[g][y] = sum(col[i]<<j for j,col in enumerate(cols))
    hist = Counter(tuple(sorted(group.values())) for group in blocks.values())
    return canonical(tuple(sorted(hist.items())),len(cols))


@lru_cache(None)
def patterns():
    data = json.loads(archive()["parent"])["geometry"]["coordinates"]["data"]["records"]
    archive_rows = []
    for i,r in enumerate(data):
        worlds,actions = propose(r["seed"],((2,0),(4,3))[i%2])
        check(ident(actions)==ident(r["actions"]),"Rewiring drift")
        for j,(a,out) in enumerate(zip(actions,r["outcomes"],strict=True)):
            w = rewire(worlds,a)
            check(ident(vars(w))==out["world"],"Unlinked training input")
            cols = clean([bytes(row) for row in inputs(w)])
            archive_rows.append((i,j,w,cols,tuple(out["won"])))
    check(len(archive_rows)==768,"Lost older receipts")
    width = min(len(cols) for i,j,w,cols,won in archive_rows if sum(won)==1)
    candidates = defaultdict(list)
    for i,j,w,cols,won in archive_rows:
        if len(cols)==width:
            path = tuple(signature(w,cols[:k]) for k in range(1,width+1))
            check(all(path),"Unsupported shape")
            candidates[path].append([i,j,won])
    good = []
    for path,rows in sorted(candidates.items()):
        outcomes = {v for i,j,v in rows}
        if len(outcomes)==1:
            v, = outcomes
            if sum(v)==1:
                good.append(dict(path=path,anchor=v.index(1),evidence=rows))
    return dict(width=width,shapes=good,examined=len(archive_rows),distinct=len(candidates),
                decisive=sum(sum(won)==1 for i,j,w,cols,won in archive_rows),
                count=sum(len(t["evidence"]) for t in good),history=ident(data))


def affine(seed,n,silent=False):
    r = Random(seed)
    names = [r.sample(range(4),4) for _ in range(n)]
    rows = [(g,x,j) for g in range(n) for x in range(4) for j in range(2)]
    r.shuffle(rows)
    filters = ([4]*10 if silent else list(range(1,8))+[r.randrange(1,8) for _ in range(3)])
    r.shuffle(filters)
    decks = []
    for mask in filters:
        tap = r.choice(TAPS)
        sign = r.randrange(2)
        decks.append(tuple(tap if ((x+4*j)&mask).bit_count()%2^sign else ALL^tap
                           for g,x,j in rows))
    return Device(tuple(decks),(1,)*10,tuple((g,names[g][x]) for g,x,j in rows),2)


def development():
    for i in range(12):
        seed = 871000000+i
        w = (locked(seed,4) if i<4 else affine(seed,4) if i<8 else scaled(seed,4,False))
        yield seed,w


def tests():
    for level,n in enumerate((4,8,16,16,8,8)):
        for j in range(64 if level<4 else 32):
            seed = 872000000+10000*level+j
            w = (locked(seed,n) if level<3 else affine(seed,n,level==5) if level!=4
                 else scaled(seed,n,False))
            yield level,seed,n,w
