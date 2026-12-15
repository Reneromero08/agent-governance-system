"""Bound the linearized residual by factoring the true prime-two ladder.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh clock259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import ceil
from flint import ctx
from atlas256 import MAX,split,EPS,angle,norms
from frame257 import factor
from limits257 import BASE,scale
from thin258 import COORD,ODD,caps,reciprocal,multiply,LIMIT
from peel227 import need,encoded,digest,save,lock,mode
import json

TOP = F(5,2)
GATE = F(2501,1000)
ONE = F(1)
ZERO = F(0)
UNIT = 10**15
LOW = 16
DIRECTIONS = split()


def design():
    data = json.loads(lock("thin258.json"))
    d = data["design"]
    need(d["sites"]==10240 and d["norms"]==COORD,"Binding")
    v = {q:F(h,10**6) for q,h in zip(COORD,d["certificate"],strict=True)}
    need(max(v.values())<2 and sum(v.values())<925 and d["rounds"]["34"]==44,"Base")
    return d,v


def anchor(v):
    c,_ = angle((2,1),64)
    S = v[25]*scale(F(5))/(2*abs(c))
    return (2*v[125]*scale(F(25))+8*abs(6*c*c-1)*S)/abs(2*c*c-1)


def price(p,b,v,cost):
    # Use the true and estimated anchor in the same bin. Hulls overlap.
    e = BASE/2**b
    sq = anchor(v)*e
    need(sq*F(5,2)<GATE-TOP,"Gate padding")
    s,t = angle((2,1),64)[1],angle(DIRECTIONS[p],64)[1]
    h = abs(s/t)*scale(F(p,5))
    low = GATE*h*v[p]*e+4*sq/F(2,25)
    high = 4*h*cost*e+4*sq/(TOP*(TOP+F(1,5)))
    return max(low,high)


def free(m):
    return m==5 or (m.denominator==1 and all(q%4!=1 for q in factor(int(m))))


def raw_product(a,b):
    c = {}
    for r,t in a.items():
        for s,z in b.items():
            c[r*s] = c.get(r*s,ZERO)+t*z
    return c


def excess(a,b):
    # T*D and the ladder end error E start strictly above ratio 900.
    high = sum(x*y for r,x in a.items() for s,y in b.items() if 5*r*s>MAX)
    err = 11*scale(F(1,1024))+10*scale(F(1,512))/128
    return high,err


def build(v):
    odd,B = caps()
    A = {m:z if free(m) else z/5/TOP for m,z in odd.items()}
    # odd caps that rely on the anchor cancellation cannot be shrunk
    need(all(F(q,5) in A for q in ODD),"Odd source")
    p = sum(A.values())
    d = {ONE:ONE,F(2):B[2],F(4):F(1,128)}
    t,err = excess(A,B)
    den = (1-p)*(1-err)-t*sum(d.values())
    need(LIMIT==900 and p<F(1,50) and den>F(97,100),"True denominator")
    w = reciprocal(A)
    # Product telescope. Every ratio is positive. The two end terms
    # of a truncated Chebyshev ladder have these absolute caps.
    cap = {**B,ONE:ONE}
    num = {}
    for k in range(9):
        num[k] = {ONE:ONE,F(2**(k+1)):cap[2**(k+1)],
                  F(2**(k+2)):cap[2**k]/128}
    # All eight even columns can share a larger majorant. Fold y9
    # by telescoping y4*(y5-y3/128) against the measured values.
    other = {m:x+v[int(m*5)]*BASE/2**LOW for m,x in A.items()}
    change = {ONE:ONE,F(16):B[16],F(32):B[32]+B[8]/128,F(64):B[16]/128}
    need(not set(change)&set(other),"Ratio support")
    num[9] = raw_product(d,{**other,**change})
    major = {r:max(x.get(r,ZERO) for x in num.values())
             for r in set().union(*(x.keys() for x in num.values()))}
    # Template for each entry in the derivative matrix. Its argument
    # is r=multiplicative shift relative to that source's leading phase.
    rows = {k:multiply(z,w) for k,z in num.items()}
    which = [(MAX//q).bit_length()-1 if q%2 else 9 for q in COORD]
    whole = sum(major.values())/den
    near = multiply(major,w)
    tail = whole-sum(near.values())
    need(whole<F(3,2) and 0<tail<F(1,10000),"Remainder")
    need(max(sum(z.values()) for z in num.values())<F(3,2),"Numerators")
    # For any source, |delta F/Ftrue| <= whole*sum(v)*eps < 1400 eps.
    need(whole*sum(v.values())<1400 and 1400*BASE/2**LOW<F(1,100),"Series")
    return rows,which,whole,tail


def rem(e):
    return 1400**2*e/(2*(1-1400*e))


def top(x,scale=UNIT):
    return ceil(scale*x)
