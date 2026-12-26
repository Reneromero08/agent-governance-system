"""Infer possible coordinate translations without wave or cube metadata.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the hidden geometry of an anonymous Picard experiment and test its arithmetic
OFF-FRAME: one occupied branch, synchronized anonymous sites, projective angles, recurrence and separate prime calibration
"""
from core import *
from functools import lru_cache
from itertools import combinations
from random import Random


def matrix(row):
    return tuple(sum(1<<j for j,y in enumerate(row) if i!=j and intersects(x,y))
                 for i,x in enumerate(row))


def meet(a,b):
    return tuple(x&y for x,y in zip(a,b,strict=True))


def pairings(rows,limit):
    full=(1<<len(rows))-1
    def pivot(mask):
        i=min((j for j in range(len(rows)) if mask>>j&1),
              key=lambda j:(rows[j]&mask).bit_count())
        rest=mask^(1<<i)
        avail=rows[i]&rest
        while avail:
            b=avail&-avail
            yield i,b.bit_length()-1,rest^b
            avail^=b

    @lru_cache(None)
    def size(mask):
        return 1 if not mask else sum(size(rest) for i,j,rest in pivot(mask))

    total=size(full)
    out=[]
    def collect(mask,perm):
        if mask==0:
            out.append(perm[:])
            return
        for i,j,rest in pivot(mask):
            if size(rest):
                perm[i],perm[j]=j,i
                collect(rest,perm)
    if total<=limit:
        collect(full,[-1]*len(rows))
    return total,out


def census(panel):
    real=[i for i,row in enumerate(panel) if all(intersects(z,[0,0]) for z in row)]
    mats={i:matrix(row) for i,row in enumerate(panel) if i not in real}
    groups={}
    def grow(prefix,mask,after):
        for i,m in mats.items():
            if i<=after:
                continue
            together=meet(mask,m) if prefix else m
            n=pairings(together,0)[0]
            if n:
                groups[prefix+(i,)]=(n,together)
                grow(prefix+(i,),together,i)
    grow((),None,-1)
    maxima=[group for group in groups if not any(set(group)<set(g) for g in groups)]
    return real,groups,maxima


def commute(a,b):
    return all(a[y]==b[x] for x,y in zip(a,b,strict=True))


def coordinate(rows,origin=0):
    orbit=[origin]
    for r in rows:
        orbit.extend([r[x] for x in orbit])
    return orbit


def systems(groups,blocks,n):
    options=[pairings(groups[g][1],50000) for g in blocks]
    counts=[c for c,_ in options]
    cases=[]
    visits=0
    def extend(rows):
        nonlocal visits
        if visits>2000000:
            return
        if len(rows)==len(blocks):
            orbit=coordinate(rows)
            cases.append(dict(shifts=rows,orbit=orbit,regular=len(orbit)==n==len(set(orbit))))
            return
        for r in options[len(rows)][1]:
            visits+=1
            if visits>2000000:
                return
            if all(commute(r,t) for t in rows):
                extend(rows+[r])
    if max(counts,default=0)<=50000:
        extend([])
    complete=visits<=2000000 and max(counts,default=0)<=50000
    return dict(groups=list(map(list,blocks)),counts=counts,independent=prod(counts),visits=visits,
                complete=complete,commuting=cases if complete else [])


def partitions(ids,groups):
    if not ids:
        yield []
    else:
        i=ids[0]
        for j in ids[1:]:
            if (i,j) in groups:
                for rest in partitions([k for k in ids if k not in (i,j)],groups):
                    yield [(i,j)]+rest


def study(panel):
    real,groups,blocks=census(panel)
    ids=[i for i in range(len(panel)) if i not in real]
    partition=sorted(x for g in blocks for x in g)==ids
    needed=[blocks] if partition else list(partitions(ids,groups))
    fits=[systems(groups,r,len(panel[0])) for r in needed]
    control=[]
    for seed in range(32):
        rng=Random(seed)
        rows=[row[:] for row in panel]
        for i in ids:
            rng.shuffle(rows[i])
        _,variants,mx=census(rows)
        pairs=list(partitions(ids,variants))
        control.append(dict(pairs=sum(len(g)==2 for g in variants),covers=len(pairs)))
    result=dict(real=real,blanks=sum(z==FULL for r in panel for z in r),
                compatible=[[list(g),v[0]] for g,v in groups.items()],maxima=list(map(list,blocks)),
                partition=partition,systems=fits,controls=control)
    print("real",real,"single",[v[0] for k,v in groups.items() if len(k)==1],
          "max",blocks,"partition",partition,"trials",len(fits),
          "controls",sum(bool(x["covers"]) for x in control),flush=True)
    for f in fits[:8]:
        print(f["counts"],f["complete"],f["visits"],len(f["commuting"]),
              sum(r["regular"] for r in f["commuting"]))
    return result


if __name__=="__main__":
    idx=sys.argv[1]
    guard(["panel"+idx],"graph"+idx)
    save("graph"+idx,study(load("panel"+idx)))
