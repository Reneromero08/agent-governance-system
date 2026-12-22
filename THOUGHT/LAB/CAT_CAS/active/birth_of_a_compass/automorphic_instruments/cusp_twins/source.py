"""Direct spatial records via translation projectors. No coefficient recurrence.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate a changed reflection scale from genuine local loss and predict an intact critical value
OFF-FRAME: normalized real modular waves, integer dual expansions, good prime erasures and a separate balanced product model
"""
from random import SystemRandom
from functools import lru_cache
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,need,load,save
from flint import arb as R,acb as C,ctx
from math import isqrt,gcd,prod
ctx.prec=245
ctx.threads=1
# (level, eta arguments including multiplicity), integral-weight multiplicative products.
bases=[
    (1,[1]*24),(2,[1,2]*8),(3,[1,3]*6),(4,[2]*12),(4,[1,4]*4+[2,2]),
    (6,[1,2,3,6]*2),(5,[1,5]*4),(8,[2,4]*4),(9,[3]*8),
    (8,[1,1,2,4,8,8]),(7,[1,7]*3),(12,[2,6]*3),(16,[4]*6),
    (15,[1,3,5,15]),(14,[1,2,7,14]),(24,[2,4,6,12]),(11,[1,11]*2),
    (20,[2,10]*2),(27,[3,9]*2),(32,[4,8]*2),(36,[6]*4),
    (23,[1,23]),(44,[2,22]),(63,[3,21]),(80,[4,20]),(108,[6,18]),
    (128,[8,16]),(144,[12,12])]


def roster():
    for N,parts in bases:
        need(sum(parts)==24 and sorted(parts)==sorted(N//p for p in parts)
             and all(not N%p for p in parts),"balance")
        m=prod(p for p in [3,5] if N%p)
        for twist in [False,True]:
            yield dict(N=N,parts=parts,m=7 if m==1 else m,twist=twist)


def eta(z,parts):
    return prod((z*j).modular_eta()**parts.count(j) for j in sorted(set(parts)))


@lru_cache(None)
def projector(m,twist):
    v=[]
    for n in range(m):
        if gcd(n,m)>1:
            v.append(0)
        elif twist:
            v.append(prod(1 if pow(n,(p-1)//2,p)==1 else -1 for p in (3,5,7) if m%p==0))
        else:
            v.append(1)
    return [z/m for z in C.dft(list(map(C,v)))]


def spatial(z,r):
    m=r["m"]
    return sum(w*eta(z+R(j)/m,r["parts"]) for j,w in enumerate(projector(m,r["twist"])) if not w.is_zero())


def nearest(x):
    return int((x+R(1)/2).floor().unique_fmpz())


def logs(r):
    row=[]
    for T in [400000,800000,1600000]:
        v=spatial(C(0,R(1)/T),r)
        need(v.imag.contains(0) and not v.real.contains(0),"log sign")
        row.append([1 if v.real>0 else -1,nearest(abs(v.real).log()*10**9)])
    return row


def arc(r,L):
    def read(j):
        z=C(R(j)/128,R(4).log()/(2*R.pi()))
        w=spatial(-1/(L*z),r)
        return [nearest(a*2**148) for a in (w.real,w.imag)]
    return [read(j) for j in range(65)]


if __name__=="__main__":
    if sys.argv[1]=="logs":
        key=list(roster())
        if "--check" in sys.argv:
            old=load("sources")
            need(sorted(map(str,key))==sorted(map(str,old)),"population")
            key=old
        else:
            SystemRandom().shuffle(key)
        save("sources",key)
        save("logs",[logs(r) for r in key])
    else:
        save("arc",[arc(r,t["request"]) for r,t in zip(load("sources"),load("centers"),strict=True)])
