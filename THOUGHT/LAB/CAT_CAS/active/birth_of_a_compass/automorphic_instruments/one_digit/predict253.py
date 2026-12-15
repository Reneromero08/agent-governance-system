"""Choose a precision tier on one anonymous noisy log packet before seeing a target.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh emit253.py --pilots | bash ../compass_cpu.sh predict253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import ceil
from pathlib import Path
import os
import sys


def data_guard(event,args):
    # Audit accidental data access in the isolated predictor process.
    if event=="open" and isinstance(args[0],(str,bytes)):
        path = Path(os.fsdecode(args[0]))
        if path.suffix in (".json",".txt",".npz",".npy",".csv") and path.name!="budgets253.json":
            if path.resolve().is_relative_to(Path(__file__).resolve().parent):
                raise PermissionError("Pilot process cannot read "+path.name)


if __name__=="__main__":
    sys.addaudithook(data_guard)

from peel227 import digest,encoded,mode,need,save
from precision252 import BUDGET,Reader
from transfer252 import NOISE,TARGETS,U,discover,line,moments,read,root

# Extend only this process's local registry. Old files are unchanged.
TARGETS[37] = (6,1)
TIERS = range(12)
N = 1535


def point(x):
    (a,b),(c,d) = moments()
    S,Q = read(a,x,b),read(c,x,d)
    if 2*Q-S*S<=0:
        return None
    X = root(2*Q-S*S)[0]
    h,k,l = discover(37,64)
    R = read(line(37/5),x)/h
    T = (read(line(37),x)-l*S*R)/k
    return [round((T+i*R*X)*U/2) for i in (1,-1)]


def transport(r,n):
    # Allow an unknown clean center anywhere within E of the pilot.
    # Then vary a *fresh* error around this unknown center by n ticks.
    S,_,H,_ = r.z
    a,_,f,g = r.errors
    s0,f0 = a*NOISE,f*NOISE
    Smax,Hmax = abs(S)+s0,abs(H)+f0
    lower = r.rad-2*NOISE*r.gap_slope-s0*s0
    upper = r.rad+2*NOISE*r.gap_slope
    if lower<=0:
        return None
    xmin,xmax = root(lower)[0],root(upper)[1]
    es,ef,eg = a*n,f*n,g*n
    step = 2*(r.gap_slope*n+s0*es)+es*es
    if lower<=step or not xmin:
        return None
    dx = step/(xmin+root(lower-step)[0])+F(1,U)
    dt = (eg+abs(r.l/r.h)*(Smax*ef+Hmax*es+es*ef))/abs(r.k)
    dy = (xmax*ef+(Hmax+ef)*dx)/abs(r.h)
    return (dt+dy)/2+F(1,U)


def decide(tape):
    need(len(tape)==N and tape[0]==0,"Need a centered pilot")
    pair = point(tape)
    out = dict(tape=digest(encoded(tape)),pilot=pair)
    if pair is None:
        return dict(out,primary=None,raw=None,transport=None)
    r = Reader(37,tape)
    need(pair==[round(y*U) for y in r.center],"Different reader")
    out["gap"] = round(r.X*U)
    for name,limit in (("primary",BUDGET),("raw",F(3,100)),("transport",BUDGET)):
        out[name] = None
        for b in TIERS:
            n = F(NOISE,2**b)
            if name=="transport":
                radius = transport(r,n)
            else:
                v = r.radius(n)
                radius = max(v) if v else None
            if radius is not None and radius<=limit:
                out[name] = b
                out[name+"_radius"] = ceil(U*radius)
                break
    return out


def run(write):
    # One row at a time. No IDs, perturbation code, clean tapes, seeds,
    # answers or linked reference files enter the decision.
    rows = []
    for line_in in sys.stdin.buffer:
        x = list(map(int,line_in.split()))
        rows.append(decide(x))
    need(len(rows)==76*5,"Pilot stream")
    data = encoded(dict(rules=list(map(str,discover(37,64))),rows=rows))
    save("budgets253.json",data,write)
    print("Sealed",len(rows),"precision decisions",digest(data))


if __name__=="__main__":
    run(mode())
