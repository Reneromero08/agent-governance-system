"""Audit the possible precision choices across every bounded pilot around a fixed tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh envelope253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import ceil
import json
from pathlib import Path

from cube253 import lookup
from grade252 import LIMIT
from peel227 import digest,encoded,lock,mode,need,save
from precision252 import Reader,BUDGET
from predict253 import TIERS,NOISE,U,root
from transfer252 import mul

TICK = F(1,U)


def limits(r):
    # Bound the gradient of the final pair at every possible pilot.
    # All absolute values below are rational and rounded roots go outward.
    S,_,H,_ = r.z
    a,_,f,g = r.errors
    s0,u0 = NOISE*a,NOISE*f
    lo = r.rad-2*NOISE*r.gap_slope-s0**2
    hi = r.rad+2*NOISE*r.gap_slope
    need(lo>0,"Singular pilot")
    xl,xh = root(lo)[0],root(hi)[1]
    need(xl>0,"Collapsed pilot")
    k0 = r.gap_slope+s0*a
    maxH = abs(H)+u0
    maxS = abs(S)+s0
    v = mul((H-u0,H+u0),(1/xh,1/xl))
    dv = max(abs(t-H/r.X) for t in v)
    diff = max(xh-r.X,r.X-xl)
    # Change of L1 norm cannot exceed L1 norm of changed row.
    T = abs(r.l/(r.h*r.k))*(u0*a+s0*f)
    Y = (diff*f+dv*r.gap_slope+maxH/xl*s0*a)/abs(r.h)
    delta = (T+Y)/2
    minimum = max(F(0),max(r.slopes)-delta)
    maximum = max(r.slopes)+delta

    def allowance(n):
        es,ef = n*a,n*f
        shift = 2*n*k0+es**2
        if lo<=shift:
            return None
        # The radius routine uses two rounded outer roots and a floored
        # center. Two last-place units dominate their separation error.
        dx = shift/(xl+root(lo-shift)[0])+2*TICK
        rem = (2*xh*TICK+TICK**2+es**2+dx**2)/(2*xl)+TICK
        nonlinear = (abs(r.l/r.k)*es*ef/abs(r.h)+maxH/abs(r.h)*rem+
                     dx*ef/abs(r.h)+TICK)/2
        return maximum*n+nonlinear

    def transported(n):
        # Worst case of the more conservative policy at the largest depth.
        lower,upper = lo-2*NOISE*k0-s0**2,hi+2*NOISE*k0
        shift = 2*(k0+s0*a)*n+(n*a)**2
        if lower<=shift:
            return None
        dx = shift/(root(lower)[0]+root(lower-shift)[0])+TICK
        dt = (n*g+abs(r.l/r.h)*((maxS+s0)*n*f+(maxH+u0)*n*a+n*n*a*f))/abs(r.k)
        dy = (root(upper)[1]*n*f+(maxH+u0+n*f)*dx)/abs(r.h)
        return (dt+dy)/2+TICK

    res = {}
    for name,threshold in (("primary",BUDGET),("raw",F(3,100))):
        first,last = None,None
        for b in TIERS:
            n = F(NOISE,2**b)
            if first is None and minimum*n<=threshold:
                first = b
            sup = allowance(n)
            if sup is not None and sup<=threshold:
                last = b
                break
        need(first is not None and last is not None and first<=last,"Unknown action")
        res[name] = [first,last]
    # If selected, transport is sufficient whenever the clean bias reserve
    # is valid. Check separately that no allowed pilot can force abstention.
    t = next((b for b in TIERS if (v:=transported(F(NOISE,2**b))) is not None
              and v<=BUDGET),None)
    res["transport_max"] = t
    res["gap"] = [xl*U//1,ceil(xh*U)]
    return res


def analyze(graded,budgets,tape):
    rows = []
    for j,(x,w) in enumerate(zip(tape,graded,strict=True)):
        r = Reader(37,x)
        span = limits(r)
        pilot = budgets[5*j:5*j+5]
        for arm in ("primary","raw"):
            lo,hi = span[arm]
            need(all(lo<=v[arm]<=hi for v in pilot),"Decision outside pilot envelope")
            status = [lookup(w["cost"],d[arm]) for d in pilot]
            # An inconclusive lower estimate is distinct from a counterexample.
            span[arm+"_guarantee"] = ("pass" if lookup(w["cost"],lo)=="pass" else
                                       "miss" if "miss" in status else "open")
        need(span["transport_max"] is not None and all(
            v["transport"]<=span["transport_max"] for v in pilot),"Transport range")
        span["transport_guarantee"] = ("pass" if w["clean"]["worst"]+BUDGET*U<=LIMIT else "open")
        rows.append(span)
    return rows


def run(write):
    src = {n:digest(lock(n)) for n in ("grades253.json","dense251.txt","budgets253.json",
                                       "cube253.py","predict253.py","precision252.py")}
    src["envelope253.py"] = digest(Path(__file__).read_bytes())
    x = [list(map(int,v.split())) for v in lock("dense251.txt").splitlines()]
    rows = analyze(json.loads(lock("grades253.json"))["rows"],
                   json.loads(lock("budgets253.json"))["rows"],x)
    for arm in ("primary","raw","transport"):
        print(arm,{s:[j for j,row in enumerate(rows) if row[arm+"_guarantee"]==s]
                   for s in ("open","miss")})
    save("envelope253.json",encoded(dict(inputs=src,rows=rows)),write)


if __name__=="__main__":
    run(mode())
