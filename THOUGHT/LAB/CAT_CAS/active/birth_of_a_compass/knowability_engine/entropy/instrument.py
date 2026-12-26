"""Compile zero-bit certificates from unordered component sets and public heights.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: anonymous grouped columns, public critical menu, binary partitions.
VERIFICATION INPUTS: no class key, no challenge, no prior scores.
"""
from receipts import HERE,read,save,pin,need,S,E
from itertools import combinations
from fractions import Fraction as F
import numpy as np
import sys
sys.path.insert(0,str(HERE.parent/"critical"))
from challenge import check,rowpair


def rank_cert(rows):
    # Full row rank of the real matrix at physical scale. A dyadic candidate
    # inverse is checked using integers, including arbitrary 1/S entry shifts.
    M=np.array(rows,object)
    m,n=M.shape
    if m>n:
        return dict(dims=[m,n],full=False)
    Q=1<<48
    B=np.array([[round(v*Q) for v in line] for line in
                np.linalg.pinv(M.astype(float)/S)],object)
    bn=F(max(sum(abs(v)) for v in B),Q)
    defect=F(max(sum(abs(v)) for v in M@B-S*Q*np.eye(m,dtype=object)),S*Q)
    bound=defect+n*bn/S
    return dict(dims=[m,n],full=bool(bound<1),bound=str(bound))


def split_sets(groups):
    for other in combinations(range(1,len(groups)),2):
        left=(0,)+other
        a=tuple(sorted(i for j in left for i in groups[j]))
        b=tuple(sorted(i for j,g in enumerate(groups) if j not in left for i in g))
        yield left,a,b


def axis(row,u,v):
    k=max(abs(u),abs(v))
    (x,e),(y,_)=row
    if k==0:
        return [([0]*len(x),1)]
    r=[round(F(u*a+v*b,k)) for a,b in zip(x,y)]
    return [(r,(e*(abs(u)+abs(v))+k-1)//k+1)]


def mean_axis(row,a,b):
    q=[len(b)*sum(x[i] for i in a)-len(a)*sum(x[i] for i in b) for x,_ in row]
    if q==[0,0]:
        return [1,0]
    return [round(F((1<<40)*v,max(map(abs,q)))) for v in q]


def search(sites,a,b):
    # In a nested menu the worst compatible answer count cannot increase.
    # Only a witnessed tie permits a lower-bound move.
    trail=[]
    lo=0
    hi=len(sites)+1
    upper=lower=None
    while hi-lo>1:
        k=(hi+lo)//2
        z=check([v for p in sites[:k] for v in p],a,b)
        trail.append([k,z["status"],z["calls"]])
        if z["status"]=="separated":
            hi=k
            upper=z
        elif z["status"]=="rival":
            lo=k
            lower=z
        else:
            break
    return dict(low=lo,high=hi if upper else None,tie=lower,separator=upper,trail=trail)


def compile_one(rows,cut,a,b):
    # Each test is restricted to the same descending sequence of heights.
    dirs=[mean_axis(r,a,b) for r in rows]
    tests=dict(raw=rows,real=[[r[0]] for r in rows],imag=[[r[1]] for r in rows],
               centroid=[axis(r,*v) for r,v in zip(rows,dirs)])
    costs={k:search(v,a,b) for k,v in tests.items()}
    result=dict(cut=cut,costs=costs,sizes=[len(a),len(b)],vertices=len(a)*len(b))
    k=costs["raw"]["high"]
    if not k:
        return result
    cert=costs["raw"]["separator"]
    W=cert["w"]
    blocks=list(zip(W[::2],W[1::2]))
    # A site transmits just one scalar. Round a projected center to 1/S.
    # The unknown measurement may instead round its output, covered here too.
    ys=[axis(r,*v)[0] for r,v in zip(rows[:k],blocks)]
    amps=[max(abs(x),abs(y)) for x,y in blocks]
    # Two roundoffs (center and packet), in addition to the old error bound.
    losses=sum(z*(e+1) for z,(_,e) in zip(amps,ys))
    score=[sum(v*z for v,z in zip(col,amps)) for col in zip(*(r for r,_ in ys))]
    low=min(score[i] for i in a)
    high=max(score[i] for i in b)
    program=dict(axes=blocks,total_cost=losses,low=low,high=high,threshold2=low+high,
                 safety=(low-high)/(2*losses),pass_bound=low-high>2*losses)
    # Destroy orientation while preserving coefficient norm. Allow refitting.
    perpendicular=[axis(r,-v,u)[0] for r,(u,v) in zip(rows,blocks)]
    rotated=check(perpendicular,a,b)
    # Do the same equations admit signed weights summing to one per side?
    M=[[S]*len(a)+[0]*len(b),[0]*len(a)+[S]*len(b)]
    M.extend([r[i] for i in a]+[-r[i] for i in b] for p in rows[:k] for r,_ in p)
    signed=rank_cert(M)
    result.update(program=program,rotated=rotated,signed=signed)
    return result


def build():
    groups=read("groups")["groups"]
    panels=[]
    for p,block in enumerate(read("menu")):
        cols=groups[p]["parts"]
        need(len(cols)==6 and sorted(sum(cols,[]))==list(range(len(block[0]))),"unassigned")
        rows=[rowpair(site) for site in block]
        points=[[S]+[r[i] for pair in rows for r,_ in pair] for i in range(len(block[0]))]
        rank=rank_cert(points)
        print(p,"affine",rank,flush=True)
        tasks=[]
        for cut,a,b in split_sets(cols):
            result=compile_one(rows,cut,a,b)
            tasks.append(result)
            print(p,cut,[(v["low"],v["high"]) for v in result["costs"].values()],
                  result.get("rotated",{}).get("status"),result.get("signed",{}).get("full"),
                  result.get("program",{}).get("pass_bound"),flush=True)
        panels.append(dict(embedding=rank,tasks=tasks))
    save("instruments",dict(menu=pin("menu.json"),groups=pin("groups.json"),
                            compiler=pin("instrument.py"),panels=panels))


if __name__=="__main__":
    build()
