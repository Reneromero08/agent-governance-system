"""Compare symmetric and angular magnitude observations on one Gaussian split pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh split228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish equal-energy complex primes using magnitude observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolated two-factor model with unknown common gain
OFF-FRAME: estimates two labeled real numbers from three observations
"""
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import product

from digitbase import finish,options,pins,require
from order212 import engine
from theory194 import proof
from cover210 import proof as arithmetic
from verify214 import threshold

R = F(1,125)
C,S = F(11753,15625),F(10296,15625)
T = F(1,100000)


def budget():
    x,y = 1,0
    for _ in range(12):
        x,y = 2*x+y,2*y-x
    require((F(x,5**6),F(y,5**6))==(C,S) and C*C+S*S==1,"Gaussian twist")
    alias = 2*R/(1-R)
    noise = 2*T/(R*(1-T))
    return (alias+noise)*(1/C+1/S)/2


def magnitude(a,b,g,angular=True):
    # Build the two reciprocal quadratics directly at the sampled heights.
    c,s = (D(11753)/15625,D(10296)/15625) if angular else (D(1),D(0))
    def factor(w,h,i,j):
        u,v = (i*c+j*h)/125,(i*h-j*c)/125
        re,im = 1-w*u+u*u-v*v,-w*v+2*u*v
        return (re*re+im*im).sqrt()
    t = D(3).sqrt()/2
    return tuple(g/(factor(a,s,i,j)*factor(b,-s,i,j))
                 for i,j in ((1,0),(D("-.5"),t),(D("-.5"),-t)))


def estimate(reports):
    # Only the three measured magnitudes and the fixed design enter here.
    x,y,z = (a.ln() for a in reports)
    u = 125*(2*x-y-z)/3
    v = 125*D(3).sqrt()*(y-z)/3
    m,n = u*15625/11753,v*15625/10296
    return (m+n)/2,(m-n)/2


def sweep():
    grid = [D(i)/4 for i in range(-8,9)]
    corners = [(0,0,0)]+list(product((-1,1),repeat=3))
    summary = {}
    example = {}
    for tag,g in (("small",D("1e-9")),("unit",D(1)),("large",D("1e9"))):
        peaks = [D(0),D(0)]
        pairs = 0
        for a,b in product(grid,repeat=2):
            Y = magnitude(a,b,g)
            if a<b:
                require(magnitude(a,b,g,False)==magnitude(b,a,g,False),"False orientation")
                swapped = magnitude(b,a,g)
                require(Y==(swapped[0],swapped[2],swapped[1]) and Y[1]!=Y[2],
                        "Unexpected orientation")
                pairs += 1
            if tag=="unit" and a in (-1,1) and a==-b:
                example[str(a)] = [format(x,".12f") for x in Y]
            for signs in corners:
                # The closed 10 ppm endpoints test a superset of the allowed reports.
                Z = [v/(1+D(d)/100000) for v,d in zip(Y,signs,strict=True)]
                x,y = estimate(Z)
                i = int(any(signs))
                peaks[i] = max(peaks[i],abs(a-x),abs(b-y))
        require(pairs==136 and max(peaks)<D("0.026519"),"Grid result")
        summary[tag] = dict(cases=len(grid)**2*len(corners),swaps=pairs,
                            peaks=[format(t,".14f") for t in peaks])
    return dict(tests=summary,example=example)


def run(args):
    src = pins("split228.py","SplitLaw.lean","cover210.py","order212.py",
               "theory194.py","verify188.py","verify214.py")
    before = engine()
    err = budget()
    props = []
    for a,b in ((err,F(26519,10**6)),(F(26519,10**6),F(3,100))):
        prop,ok = threshold(a,b,True)
        require(ok,"Threshold")
        props.append(prop)
    with localcontext() as context:
        context.prec = 60
        data = sweep()
    law = proof("SplitLaw",("swap","samples","inverse"))
    receipt = arithmetic({"splitBound":props})
    require(engine()==before,"Engine changed")
    print(err,law["status"],data["tests"]["unit"],data["example"])
    finish("split228.json",src,args.write,engine=before,radius=str(err),law=law,
           arithmetic=receipt,results=data,scope="Isolated Gaussian pair. Lean covers exchange, "
           "first harmonic inversion and numerical comparisons. The analytic remainder and "
           "continuous two-query lower bound are written arguments.")


if __name__=="__main__":
    run(options(__doc__))
