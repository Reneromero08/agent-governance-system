"""Audit the arithmetic of a shared frequency grid with independent enumeration and Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_filter224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a representation before seeing any comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one uniform readout for a degree-two Euler product
OFF-FRAME: separate arithmetic and analytic parts of the error budget
"""
from fractions import Fraction as Q
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE, options, finish, pins, require
from order212 import engine
from shared_log import P, POWERS, A, T, NOISE, FAR, verify, scale, amplitude, local, envelope
from theory194 import proof
from verify188 import find_lean_binary
from verify214 import threshold

SRC = ("verify_filter224.py","FilterLaw.lean","shared_log.py","gas_preflight.py","sigma224.py",
       "cover210.py","order212.py","theory194.py","prove210.py","verify188.py","verify214.py")


def run(args):
    out = "verify_filter224.json"
    require(not args.write or not (HERE/out).exists(),"Existing filter proof")
    src = pins(*SRC)
    before = engine()
    ver = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in ver,"Wrong kernel")
    cert = proof("FilterLaw",("noBudget","mixture","combine"))
    best,choices = verify()
    r,m = best["order"],best["m"]
    require((r,m,A,T)==(6,80,132,Q(1,100000)),"Unexpected constants")
    # Independent inventory by trial division, including 128=2^7.
    ns = {}
    for n in range(2,327):
        d = next(a for a in range(2,n+1) if n%a==0)
        k,l = 0,n
        while l%d==0:
            l,k = l//d,k+1
        if l==1:
            ns[n] = k
    require(ns==POWERS and tuple(n for n,k in ns.items() if n<=163 and k==1)==P,"Inventory")
    clauses = []
    def claim(a,b):
        term,ok = threshold(Q(a),Q(b))
        require(ok,"Scalar bound reversed")
        clauses.append(term)
    claim(Q(9,7),Q(7,5)-Q(7,64))
    claim(2*T/(1-T),NOISE)
    claim(Q(14,2**24),FAR)
    claim(Q(84*7,10)+6,Q(A,2))
    claim(163,2*109)
    claim(167,2*109)
    claim(6001,109**2)
    for n,k in ns.items():
        claim(Q(2,k)**7,amplitude(n)**7*n**9)
    rows = []
    for p in (P if args.write else reversed(P)):
        claim(p**7,scale(p)**5)
        # Compute the exact sum without rounding each leakage contribution.
        terms = {n:amplitude(n)*Q(p+n,6*m*abs(p-n))**r
                 for n in ns if n!=p and n<=2*p}
        charge = local(p,r)/m**r
        exact = sum(terms.values())
        claim(exact,charge)
        high = scale(p)*(NOISE+FAR+Q(32,m**r)+charge)
        require(high==envelope(p,r,m),"Budget changed")
        claim(high,Q(3,100))
        rows.append(dict(prime=p,upper=str(high),noise=str(scale(p)*NOISE),near=str(scale(p)*charge),
                         aliases=str(scale(p)*FAR),remote=str(scale(p)*Q(32,m**r)),
                         worst_term=max(terms,key=terms.get)))
    rows.sort(key=lambda a:a["prime"])
    clauses.sort()
    extra = arithmetic({"bounds"+str(j):clauses[j:j+16] for j in range(0,len(clauses),16)})
    require(sum(extra["counts"].values())==len(clauses) and before==engine(),"Proof drift")
    print(ver,cert["status"],len(clauses),"comparisons",best)
    finish(out,src,args.write,engine=before,version=ver,certificate=cert,arithmetic=extra,rows=rows,
           choices=choices,best=best,
           scope="Three ordered-ring inequalities and integer comparisons after reduction. "
                 "Integer inventory and reduction checked in Python. Fourier, logarithm, local-root "
                 "and integral arguments are on paper. No wave or Maass state is certified.")


if __name__=="__main__":
    run(options(__doc__))
