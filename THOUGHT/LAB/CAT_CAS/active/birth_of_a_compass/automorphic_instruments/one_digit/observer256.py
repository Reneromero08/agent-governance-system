"""Forecast before seeing a level ID or a fresh packet at the target prime.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh collect256.py --pilots | bash ../compass_cpu.sh observer256.py | bash ../compass_cpu.sh collect256.py --prices --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from functools import cache
import os
import sys
from pathlib import Path


def protect(event,args):
    if event=="open" and isinstance(args[0],(str,bytes)):
        p = Path(os.fsdecode(args[0])).resolve()
        if p.is_relative_to(Path(__file__).resolve().parent) and p.suffix in (
                ".json",".txt",".npz",".npy",".csv",".pkl"):
            raise PermissionError("No auxiliary files during pricing")


if __name__=="__main__":
    sys.addaudithook(protect)


from peel227 import digest,encoded,need
from precision252 import Reader,combine,plus
from transfer252 import NOISE,U,discover,read,root,width
from thin256 import N, P, GRID, rows

TIERS = range(12)
POLICIES = ("switch","raw","gap","margin")

def parts(tape,p,method):
    w,b = rows(*method)
    return tuple(read(v,tape,c) for v,c in zip(w,b,strict=True))


def point(tape,p,method):
    S,Q,H,G = parts(tape,p,method)
    h,k,l = discover(p,64)
    if 2*Q-S*S<=0:
        return None
    X = root(2*Q-S*S)[0]
    return [round((G/k-l*S*H/(h*k)+sign*X*H/h)*U/2) for sign in (1,-1)]


class Instrument(Reader):
    # Keep the exact inherited radius, bound, and attack evaluator.
    def __init__(self,tape,p,method):
        self.p,self.method = p,method
        self.rows,_ = rows(*method)
        a,q,f,g = self.rows
        self.z = S,Q,H,G = parts(tape,p,method)
        self.h,self.k,self.l = h,k,l = discover(p,64)
        self.R = H/h
        self.T = (G-l*S*self.R)/k
        self.rad = 2*Q-S*S
        need(self.rad>0,"Nonpositive gap")
        self.X = X = root(self.rad)[0]
        self.center = plus(self.T,X*self.R)
        self.errors = [width(w)/NOISE for w in self.rows]
        self.gap_slope,self.anchor = combine((-S,F(1)),(a,q))
        self.slopes,self.signs = [],[]
        for sign in (1,-1):
            # Add the two response rows before taking the L1 norm.
            t = (-l*self.R/k,0,-l*S/(h*k),1/k)
            y = (-self.R*S/X,self.R/X,X/h,0)
            weights = [(u+sign*v)/F(2) for u,v in zip(t,y,strict=True)]
            size,v = combine(weights,self.rows)
            self.slopes.append(size)
            self.signs.append(v)


def ticket(policy,b,margin,small):
    if policy=="switch":
        return ((4,b) if b in (0,1) else (5,5) if b in (2,3) else None)
    if policy=="gap" and small:
        return (5,5)
    depth = margin if policy in ("margin","gap") else b
    return None if depth is None else (4,depth)


def decide(y,m):
    need(m in GRID and len(y)==N and y[0]==0,"Anonymous packet")
    method = (m,4)
    pred = point(y,P,method)
    b,w,small = None,None,False
    if pred is not None:
        r = Instrument(y,P,method)
        need(pred==[round(z*U) for z in r.center],"Independent weight")
        small = r.rad<F(1,9)
        for d in TIERS:
            a = r.radius(F(NOISE,2**d))
            if a is not None:
                if b is None and max(a)<=F(3,100):
                    b = d
                if max(a)<=F(26,1000):
                    w = d
                    break
    return dict(method=m,tape=digest(encoded(y)),raw=b,margin=w,small=small,
                choice={k:ticket(k,b,w,small) for k in POLICIES})


if __name__=="__main__":
    result = []
    for packet in sys.stdin.buffer:
        key,*values = packet.split()
        result.append(decide(list(map(int,values)),key.decode("ascii")))
    need(len(result)==len(GRID)*380,"Incomplete book")
    sys.stdout.buffer.write(encoded(dict(rules=list(map(str,discover(P,64))),rows=result)))
