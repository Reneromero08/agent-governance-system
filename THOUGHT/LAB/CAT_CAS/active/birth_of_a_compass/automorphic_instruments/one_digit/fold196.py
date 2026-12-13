"""Outward rational checks for omitted folded modes at three spectral lines.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fold196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import factorial,isqrt

from band196 import finish,options,pins,require
from theory194 import proof

PI_LOW,PI_HIGH = Q(3141,1000),Q(22,7)
STEP = Q(1,10**18)


def sqrt_up(q):
    v = q/(STEP**2)
    z = (isqrt(v.numerator//v.denominator)+1)*STEP
    require(z*z>=q,"Square root")
    return z


def exp_minus(x):
    require(x>0,"Positive argument needed")
    return 1/sum(x**j/factorial(j) for j in range(160))


def envelope(N,delta,a):
    # Sine lower Taylor polynomial for 0 < delta < 1.
    require(0<delta<1,"Shift")
    sine = sum((-1)**j*delta**(2*j+1)/factorial(2*j+1) for j in range(4))
    require(2*PI_LOW*sine>a and a*N>198*delta and a*N>Q(11,2),"Invalid shift bound")
    F = 4*N*N*sqrt_up(PI_HIGH/(2*a*N))*exp_minus(a*N-198*delta)/(a*N-Q(11,2))
    q = Q(N+1,N)**2*exp_minus(a)
    require(0<q<1,"No decay")
    first = Q(1)
    if N in (37,41):
        require(all(N%k for k in range(2,isqrt(N)+1)) and (N+1)**2<49*N,"Prime bound")
        first = Q(7,2*N)
    integral = F*(first+q/(1-q))
    absolute = integral*Q(16,1000)
    relative = 2*absolute
    require(relative<1,"Denominator may vanish")
    ratio = 2*relative/(1-relative)
    return dict(shift=str(delta),slope=str(a),first=str(first),geometric=float(q),
                folded=float(integral),absolute=float(absolute),ratio=float(ratio)),ratio


def factors():
    # All three lines, |Im s| <= 100, r in [196,198].
    bc = (196**2-100**2)//4
    require(bc==7104 and exp_minus(2*PI_LOW*48)<Q(1,50),"Gamma range")
    k = Q(51,100)
    b = 4*PI_HIGH**3*sqrt_up(PI_HIGH)
    norm = [b*k/bc,b*PI_HIGH/(bc*Q(4,5)**2*6*48),b*PI_HIGH**2*k/(bc*bc)]
    require(max(norm)<Q(16,1000),"Normalization")
    upper = [sum(Q(1,j**s) for j in range(1,11))+Q(1,(s-1)*10**(s-1)) for s in (2,3)]
    require(upper[0]*upper[1]<2,"Euler lower bound")
    return list(map(float,norm))


def run(write):
    src = pins("fold196.py","Fold.lean","theory194.py","budget192.py","verify188.py","GAS196.md")
    theorem = proof("Fold",("charge","ratio"))
    norms = factors()
    rows = {}
    for n,d,a,limit in [(37,55,328,Q(2,10**7)),(41,69,399,Q(1,10**12)),(48,85,471,Q(1,10**24))]:
        data,ratio = envelope(n,Q(d,100),Q(a,100))
        require(ratio<limit,"Ratio budget at "+str(n))
        rows[str(n)] = dict(data,certified_below=str(limit))
    print(theorem["status"],norms,rows)
    finish("fold.json",src,write,proof=theorem,norms=norms,rows=rows,
           scope="Exact r and coefficients. Analytic inequalities on paper. Rounded displays for rational bounds.")


if __name__=="__main__":
    run(options(__doc__).write)
