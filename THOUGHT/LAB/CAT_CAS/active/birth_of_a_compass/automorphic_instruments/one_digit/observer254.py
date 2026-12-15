"""Price a projected split-prime pair using one perturbed packet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh observer254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from functools import cache
import sys

from peel227 import digest,encoded,mode,need,save
from predict253 import N,TIERS,transport,data_guard
from precision252 import Reader,BUDGET,combine,plus
from repair253 import projection
from transfer252 import NOISE,U,TARGETS,discover,read,root,width,line,moments

P = 41
TARGETS[P] = (5,4)
METHODS = ("local","full")
POLICIES = ("raw","primary","transport","switch")


@cache
def rows(p,method):
    (s,bs),(q,bq) = moments()
    g = {"local":line,"full":projection}[method](p)
    vectors = (s,q,line(p/5),g)
    need(all(len(w)==N and sum(w)==0 for w in vectors),"Gain invariance")
    return vectors,(bs,bq,0,0)


def parts(tape,p,method):
    w,b = rows(p,method)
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
        self.rows,_ = rows(p,method)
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


def choose(raw,conservative):
    return 0 if raw==0 else conservative


def quote(tape,p,method):
    prices = dict.fromkeys(POLICIES)
    estimate = point(tape,p,method)
    if estimate is None:
        return prices
    r = Instrument(tape,p,method)
    need(estimate==[round(x*U) for x in r.center],"Independent point")
    for b in TIERS:
        n = F(NOISE,2**b)
        values = r.radius(n)
        if values is not None:
            for key,t in (("raw",F(3,100)),("primary",BUDGET)):
                if prices[key] is None and max(values)<=t:
                    prices[key] = b
        if prices["transport"] is None:
            v = transport(r,n)
            if v is not None and v<=BUDGET:
                prices["transport"] = b
        if all(prices[key] is not None for key in POLICIES[:3]):
            break
    prices["switch"] = choose(prices["raw"],prices["transport"])
    return prices


def decide(tape,p=P):
    need(len(tape)==N and tape[0]==0,"Isolated centered packet")
    return dict(tape=digest(encoded(tape)),**{m:quote(tape,p,m) for m in METHODS})


def guard(event,args):
    # Retain the file guard of Study 253 and close its output exception.
    if event=="open" and isinstance(args[0],(str,bytes)):
        import os
        from pathlib import Path
        name = Path(os.fsdecode(args[0])).name
        if name=="budgets253.json":
            raise PermissionError("Earlier decisions prohibited")
        if name=="prices254.json":
            return
    data_guard(event,args)


if __name__=="__main__":
    sys.addaudithook(guard)
    # Each call sees one anonymous row. All oracle work happens elsewhere.
    decisions = [decide(list(map(int,x.split()))) for x in sys.stdin.buffer]
    need(len(decisions)==380,"Incomplete purchase book")
    rec = encoded(dict(rules=list(map(str,discover(P,64))),rows=decisions))
    save("prices254.json",rec,mode())
    print("Prices",len(decisions),digest(rec))
