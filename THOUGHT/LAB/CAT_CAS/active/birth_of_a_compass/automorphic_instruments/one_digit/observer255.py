"""Price one instrument using an anonymous perturbed packet and a synthetic spacing survey.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh collect255.py --pilots | bash ../compass_cpu.sh observer255.py | bash ../compass_cpu.sh collect255.py --prices --check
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


from peel227 import digest,encoded,mode,need,save
from predict253 import N,TIERS,transport
from precision252 import Reader,BUDGET,combine,plus
from selector255 import selection,admissible,P
from transfer252 import NOISE,U,TARGETS,discover,read,root,width,line,moments

TARGETS[P] = (7,2)
METHODS = ("selected","old","edge")
POLICIES = ("margin","raw","transport","switch")
MARGIN = F(26,1000)


@cache
def rows(p,method):
    need(p==P,"Wrong target")
    spec,bank = selection()
    need(admissible(spec["chosen"]),"No acceptable grid")
    vectors,b = bank[method]
    need(all(len(w)==N and sum(w)==0 for w in vectors),"Gain invariance")
    return vectors,b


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


def decide(tape,m):
    need(len(tape)==N and tape[0]==0 and m in METHODS,"One anonymous packet")
    out = dict(method=m,tape=digest(encoded(tape)),**dict.fromkeys(POLICIES))
    if point(tape,P,m) is None:
        return out
    r = Instrument(tape,P,m)
    need(point(tape,P,m)==[round(y*U) for y in r.center],"Independent point")
    for b in TIERS:
        n = F(NOISE,2**b)
        a = r.radius(n)
        if a is not None:
            for key,t in (("raw",F(3,100)),("margin",MARGIN)):
                if out[key] is None and max(a)<=t:
                    out[key] = b
        e = transport(r,n)
        if e is not None and e<=BUDGET and out["transport"] is None:
            out["transport"] = b
        if all(out[k] is not None for k in POLICIES[:3]):
            break
    out["switch"] = 0 if out["raw"]==0 else out["transport"]
    return out


if __name__=="__main__":
    # Output only on stdout. Commit and compare in the outer process.
    result = []
    for packet in sys.stdin.buffer:
        key,*values = packet.split()
        result.append(decide(list(map(int,values)),key.decode("ascii")))
    need(len(result)==len(METHODS)*380,"Incomplete book")
    sys.stdout.buffer.write(encoded(dict(rules=list(map(str,discover(P,64))),rows=result)))
