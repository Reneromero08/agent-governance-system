"""Bracket worst-case error for the same log-magnitude grid with two independent arguments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh brackets224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 bound estimator error on the same readings in both directions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: minimax radius for real local weights in the stated Euler-product class
OFF-FRAME: bounds for a free local factor and a common grid of magnitude readouts
"""
from fractions import Fraction as Q
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE, check, finish, options, pins, require
from gas_preflight import top
from order212 import engine
from shared_log import P,T,verify,envelope
from theory194 import proof
from verify188 import find_lean_binary
from verify214 import threshold

SRC = ("LogBracket.lean","brackets224.py","gas_preflight.py","shared_log.py",
       "verify_filter224.py","verify_filter224.json","order212.py","theory194.py",
       "cover210.py","prove210.py","verify188.py","verify214.py")


def run(args):
    out = "brackets224.json"
    require(not args.write or not (HERE/out).exists(),"Existing brackets")
    src = pins(*SRC)
    before = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Wrong kernel")
    laws = proof("LogBracket",("perturb","endpoints"))
    prior = check("verify_filter224.json")
    best,_ = verify()
    require(prior["best"]==best and T==Q(1,100000) and prior["engine"]==before,"Prior proof")
    old = {v["prime"]:Q(v["upper"]) for v in prior["rows"]}
    require(tuple(old)==P and len(prior["rows"])==len(P),"Target drift")
    rows,checks = [],[]
    def claim(x,y,strict=False):
        line,ok = threshold(Q(x),Q(y),strict)
        require(ok,"Inequality failed")
        checks.append(line)
    for p in (P if args.write else reversed(P)):
        u,r = top(p,25),top(p,14)
        claim(1,p**5*u**2)
        claim(1,p**7*r**5)
        claim(r,1,True)
        z = r/(1-r*r)
        h = Q((10**12*T//(u+(1+T)*z))-1,10**12)
        claim(0,h,True)
        claim(h,2,True)
        claim(h*z,1,True)
        claim(h*(u+z),T*(1-h*z),True)
        error = h*(u+z)/(1-h*z)
        hi = envelope(p,best["order"],best["m"])
        require(hi==old[p],"Upper bound drift")
        claim(h,hi)
        rows.append(dict(prime=p,u=str(u),r=str(r),z=str(z),weight=str(h),
                         relative_bound=str(error),upper=str(hi)))
    rows.sort(key=lambda v:v["prime"])
    low,i = max((Q(x["weight"]),x["prime"]) for x in rows)
    high,j = max((Q(x["upper"]),x["prime"]) for x in rows)
    claim(Q(12458,10**6),low)
    claim(high,Q(29839,10**6),True)
    claim(high,Q(12,5)*low,True)
    checks.sort()
    cert = arithmetic({"bracket"+str(j):checks[j:j+24] for j in range(0,len(checks),24)})
    require(sum(cert["counts"].values())==len(checks) and before==engine(),"Proof changed")
    print(laws["status"],len(checks),i,float(low),j,float(high),float(high/low))
    finish(out,src,args.write,engine=before,version=version,lemmas=laws,arithmetic=cert,
           rows=rows,lower=str(low),upper=str(high),low_prime=i,high_prime=j,
           scope="One fixed grid and normalization, worst absolute error across all 38 prime weights. "
                 "Explicit independent Euler-factor family. The lower construction also works with all "
                 "complex queries at Re s >= 7/5. No claim of two genuine Maass forms. "
                 "Real and complex analytic reductions remain on paper.")


if __name__=="__main__":
    run(options(__doc__))
