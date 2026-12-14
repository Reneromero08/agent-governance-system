"""Certify the scalar resolution threshold and independent disk inequalities with exact arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh resolution224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from fractions import Fraction as Q
from math import isqrt
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE, finish, options, pins, require
from gas_boxes208 import SCALE, delta, power_box, square_bounds
from order212 import engine
from tail224 import PROBES, MARK, PRIMES as LIST, LIMIT, SCALE as DEN, geometry
from theory194 import proof
from verify188 import find_lean_binary
from verify214 import threshold

SRC = ("resolution224.py","gas_boxes208.py","GasResolution.lean","theory194.py","order212.py","cover210.py",
       "prove210.py","verify188.py","verify214.py","tail224.py","reach218.py","shift212.py","verify_shift212.py")
LAWS = ["identity","angular","cross","least","monotone","common","ambiguous","widen"]
ACC,T,END = Q(3,100),Q(1,100000),179
PRIMES = tuple(p for p in range(2,END+1) if all(p%d for d in range(2,p)))


def score(p,h):
    # Square the critical relative tolerance. w^2 = p^5 / (1+p^5)^2.
    v = h*h*Q(p**5,(1+p**5)**2)
    return 4*v/(1+v)**2


def record(p,clauses):
    def compare(x,y,strict=False):
        s,ok = threshold(Q(x),Q(y),strict)
        clauses.append(s)
        return ok
    # Tolerance in units of 10^-12. Ten ppm is ten million ticks.
    tau = score(p,ACC)
    k = isqrt(tau.numerator*10**24//tau.denominator)
    a,b = Q(k,10**12),Q(k+1,10**12)
    require(compare(a*a,tau) and compare(tau,b*b,True),"Rounding")
    resolvable = compare(T*T,tau)
    require(resolvable==(p<=31),"Prime break")
    # Largest possible half separation at fixed tolerance, as a
    # supremum. Bracket by integer bisection at one nanounit.
    scale = 10**9
    l,r = 0,2*scale
    while r-l>1:
        m = (l+r)//2
        if score(p,Q(m,scale)) < T*T:
            l = m
        else:
            r = m
    x,y = Q(l,scale),Q(r,scale)
    saturated = compare(score(p,2),T*T,True)
    require(compare(score(p,x),T*T,True) and (saturated or compare(T*T,score(p,y))),"Radius")
    if saturated:
        x = Q(2)
    # Verify the uniform angular majorant and a concrete ambiguous pair.
    require(compare(Q(32,p**5),1),"Boundary")
    example = compare(score(p,Q(1,25)),T*T,True)
    require(example==(p>=37),"Symmetric pair")
    # The existing t=1 site is sufficient through 31. Lower-bound
    # the squared contrast for any gap of at least 2*ACC in [-2,2].
    u,v = power_box(p,(5,0)),power_box(p,(5,1))
    distance = Q(square_bounds(delta(u,v))[0],SCALE*SCALE)
    top = Q(u[0][1],SCALE)
    bound = ACC**2*distance*(1-Q(1,p**5))**2/(1+top)**8
    require(compare((T/(1-T))**2,bound,True)==resolvable,"Fixed site bound")
    require(compare(bound,tau),"Implausible fixed site margin")
    return dict(prime=p,site_lower_squared=str(bound),squared=str(tau),ppm_millionths=[k,k+1],resolvable=resolvable,
                worst_radius=list(map(str,(x,y))),saturated=saturated,ambiguous_at_004=example)


def run(args):
    out = "resolution224.json"
    require(not args.write or not (HERE/out).exists(),"Existing resolution record")
    src = pins(*SRC)
    before = engine()
    ver = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in ver,"Wrong Lean")
    laws = proof("GasResolution",tuple(LAWS))
    clauses = []
    rows = [record(p,clauses) for p in (PRIMES if args.write else reversed(PRIMES))]
    rows.sort(key=lambda r:r["prime"])
    require([r["prime"] for r in rows if r["saturated"]]==[179],"Saturation threshold")
    # Independent of any forecasts. The second, weaker envelope needs
    # only the bounded Hecke eigenfunction estimate for the omitted roots.
    bounds = [geometry(p,c) for p in PROBES for c in sorted({p,max(p,MARK)})]
    weak = {}
    for r in bounds:
        d,k,w,h = (Q(r[x]) for x in ("diameter","allowance","widened","log_bound"))
        require(0<h<1 and k*(1-h)==h and w==T+(1+T)*k and d<k<1,"Disk condition")
        cut = r["cutoff"]
        if cut not in weak:
            tail = sum((DEN+q*q-1)//(q*q) for q in LIST if q>cut)
            upper = 4*(Q(tail,DEN)+Q(1,LIMIT))/(1-Q(1,cut**2))
            require(h<upper<1,"Hecke bound")
            clauses.extend([threshold(h,upper,True)[0],threshold(upper,Q(1),True)[0]])
            weak[cut] = dict(log_bound=str(upper),allowance=str(upper/(1-upper)))
        clauses.append(threshold(d,k,True)[0])
    clauses.sort()
    cert = arithmetic({"clause"+str(i):clauses[i:i+24] for i in range(0,len(clauses),24)})
    require(sum(cert["counts"].values())==len(clauses) and before==engine(),"Proof drift")
    print(ver,len(rows),len(clauses),"comparisons",laws["status"])
    for r in rows:
        if r["prime"] in (31,37,139,157,179):
            print(r["prime"],r["ppm_millionths"],r["worst_radius"])
    finish(out,src,args.write,version=ver,engine=before,laws=laws,arithmetic=cert,rows=rows,
           accuracy=str(ACC),tolerance=str(T),bounds=bounds,hecke={str(k):v for k,v in weak.items()},
           scope="Rational identities and scalar bounds, "
           "plus exact integer comparisons from the analytic reduction. Complex analysis, "
           "the reduction itself and Maass inputs are outside this Lean certificate.")


if __name__=="__main__":
    run(options(__doc__))
