"""Translate hot and cold linear observations to one public integer prefix.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: public scale interval, prefix length, precision and analytic envelopes.
VERIFICATION INPUTS: none. No field list or character data.
"""
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import json
import sys

from flint import arb as R, ctx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"conductor"))
from bank import forms, count, prime, check
ctx.prec = 576
ctx.threads = 1
PI = R.pi()
U, A, N, BITS, WIDTH = 8192, 24, 2**21, 320, 2048
SHORT = 128
B = 1 << BITS
DELTA = Q(1,2**104)
GAP = Q(1,2**18)
BETA = 2*PI**2/(A*U)


def receipt(name,obj):
    path = HERE/name
    text = json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(text)
    else:
        check(sys.argv[1:]==["--check"] and path.read_text()==text,name)


def real(q):
    return R(q.numerator)/q.denominator


def dyad(x):
    v = int((x.mid()*B+R(1)/2).floor().unique_fmpz())
    check(abs(v-x*B)<1,"dyadic error")
    return v


def bound():
    # Universal analytic margins for this band. No witness-dependent fits.
    eps = 4*R(-A).exp()
    sep = (R(A)/(A+U))**2/2
    check(eps < R(1)/100 and sep-58*eps>real(GAP),"tangent")
    check(2*eps < (A-R(1)/2)/(4*U),"pilot resolution")
    # The two hot factors and two cold factors never exceed L.
    L = 4*R(4*A).exp()
    q = (-BETA).exp()
    tail = q**(N+1)*((N+1)/(1-q)+q/(1-q)**2)
    cold = R(-A).exp()
    omitted = cold**9*(9/(1-cold)+cold/(1-cold)**2)
    # Each table value is accurate to 3/B, each multiplier to 1/B.
    rounding = 4*(3*L+1)*N*(N+1)/(2*B)
    total = rounding+2*L*(tail+omitted)
    check(total<real(DELTA),"prefix budget")
    # The pilot hot sum uses no tangent multiplier.
    pilot = (tail+R(3)*N*(N+1)/(2*B))*2*PI/(A*R(U).sqrt())
    check(pilot < R(2)**-200, "pilot")
    return dict(gap_lower=float((sep-58*eps).lower()),eps=float(eps),
                dyad=float(rounding),hot=float(2*L*tail),cold=float(2*L*omitted),
                total=float(total),pilot=float(pilot))


@lru_cache(None)
def tables():
    out = []
    for t in (2*BETA,BETA):
        def power(n):
            return dyad((-n*t).exp())
        out.append(([power(i*WIDTH) for i in range(1+N//WIDTH)],
                    [power(i) for i in range(WIDTH)]))
    return out


def weight(table,n):
    a,b = table
    i,j = divmod(n,WIDTH)
    return a[i]*b[j] >> BITS


def combine(terms):
    # Return two unnormalized integer dot products and the short prefix.
    fast,slow = tables()
    x,y = 0,0
    direct = [0]*SHORT
    for n,v in terms:
        if not 1<=n<=N:
            raise ArithmeticError("norm")
        x += v*weight(fast,n)
        y += v*weight(slow,n)
        if n<=SHORT:
            direct[n-1] += v
    return (x,y,*direct)


def pair(a,b):
    return tuple(x-y for x,y in zip(a,b,strict=True))


@lru_cache(None)
def factors(t):
    x = R(U)/t
    z = A*x
    # Match derivatives of the two leading terms in local exponential units.
    derivatives = [1/(2*z)-j for j in (1,2)]
    c = derivatives[1]/derivatives[0]
    check(2<c<3,"slope")
    # Order is hot 1,2 then cold 1,2. Signs implement the tangent difference.
    a = z.exp()
    gain = 2*PI/(A*(U*x).sqrt())
    multipliers = [-c*a*gain,a*a*gain/2,c*a,-a*a]
    v = tuple(dyad(m) for m in multipliers)
    cold = tuple(sum(v[1+j]*dyad((-n*j*z).exp()) for j in (1,2))
                 for n in range(1,9))
    return v[:2],cold


def uncorrected(t,readings):
    hot,cold = factors(t)
    num = sum(x*y for x,y in zip(hot,readings[:2]))+sum(
          x*y for x,y in zip(cold,readings[2:10]))
    return Q(num,B*B)


def pilot(first):
    # Monotone prediction, with no candidate tables. The fixed dyadic
    # measurement carries less than 2^-200 absolute error in these units.
    observed = real(Q(first,B))*2*PI/(A*R(U).sqrt())
    eps = 4*R(-A).exp()
    def leading(t):
        x = R(U)/t
        return x.sqrt()*(-A*x).exp()
    lo,hi = U//2,U+1
    while lo<hi:
        mid = (lo+hi)//2
        if leading(mid).mid() < observed.mid():
            lo = mid+1
        else:
            hi = mid
    def allowed(t):
        q = leading(t)
        return not abs(q-observed)>q*eps+R(2)**-200
    return [t for t in range(max(U//2,lo-1),min(U,lo)+1) if allowed(t)]


if __name__ == "__main__":
    print(bound())
