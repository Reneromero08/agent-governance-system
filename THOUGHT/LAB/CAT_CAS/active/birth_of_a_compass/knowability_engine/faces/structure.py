"""Retrospective exact rank in class coordinates, without measured weights.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from math import gcd
from functools import reduce
from flint import fmpz_mat,ctx
from ledger23 import read,need,save,pin,HERE
import sys
sys.path.insert(0,str(HERE.parent/"companion"))
from derive import possible,directions,reduce_form
ctx.threads=1


def rank_check(ds,sizes,bank):
    rows=[[-2]*sum(sizes)]+[[] for _ in bank]
    coverage=[]
    names=[]
    for d,n in zip(ds,sizes,strict=True):
        forms=possible(d)
        cycle=[forms[0]]
        for j in range(n):
            s=set(directions(cycle[-1])[0])-set(cycle)
            need(len(s)==1,"unique step")
            cycle.extend(s)
        need(sorted(cycle)==forms,"forms")
        names.extend([(d,j) for j in range(1,n+1)])
        used=set()
        for p,row in zip(bank,rows[1:],strict=True):
            b=next((v for v in range(1,2*p,2) if (d+v*v)%(4*p)==0),None)
            a=[0]*n
            if b is not None:
                index=cycle.index(reduce_form(p,b,(d+b*b)//(4*p)))
                if index==0:
                    a=[-2]*n
                else:
                    a[index-1]=1
                used.add(index)
            row.extend(a)
        coverage.append(dict(field=d,unseen=sorted(set(range(n+1))-used)))
    A=fmpz_mat(rows)
    Z,nullity=A.nullspace()
    need(A.rank()+nullity==len(names),"rank")
    kernels=[]
    for c in range(nullity):
        raw=[int(Z[j,c]) for j in range(len(names))]
        common=reduce(gcd,raw)
        v=[x//common for x in raw]
        need(all(sum(x*y for x,y in zip(row,v,strict=True))==0 for row in rows),"kernel")
        kernels.append([[d,i,x] for (d,i),x in zip(names,v,strict=True) if x])
    return dict(rank=A.rank(),missing=coverage,kernels=kernels)


if __name__=="__main__":
    seq=read("private")["primes"]
    data=[]
    for m in read("../entropy/menu_key")["info"]:
        pair=[rank_check(m["fields"],m["sizes"],seq[s]) for s in range(2)]
        print(pair,flush=True)
        data.append(pair)
    save("structure",dict(panels=data,source=pin("private.json")))
