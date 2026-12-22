"""Independent integer enclosures for all projected endpoint costs.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds
"""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import json,sys
def must(ok,label):
    if not ok:
        raise ValueError(label)
S=10**18
def up(n,d):
    return -(-n//d)
def read(path):
    a=json.loads(Path("../picard_unpaired/"+path+".json").read_text())
    must(a["center"]=="64.64224840134801","energy")
    return {(i,j):(l*S//a["scale"],up(u*S,a["scale"])) for i,j,l,u in a["rows"]}
def product(a,b):
    t=[x*y for x in a for y in b]
    return min(t)//S,up(max(t),S)
def sub(a,b):
    return a[0]-b[1],a[1]-b[0]
def root(u):
    return isqrt(isqrt(u))
def weight(n,power):
    # upper bound, in units of 1/S, on n^(-power/4)
    d=n**power
    v=root(S**4//d)+1
    must(v**4*d>=S**4,"root")
    return v
def mag(a):
    return max(abs(t) for t in a)
def lower(a):
    return max(0,a[0],-a[1])
def times(a,b):
    return up(a*b,S)
def square_sum(q):
    for j in range(1,isqrt(q//2)+1):
        i=isqrt(q-j*j)
        if i*i+j*j==q:
            return i,j
    raise ValueError(q)
W=read("odd")
E=read("cosine")
d2=sub(product(E[4,1],E[4,1]),E[17,0])
d=isqrt(d2[0]*S),isqrt(d2[1]*S)+1
must(W[4,1]==(S,S) and d[0]>9*S//10,"chart")
def newton(t):
    last,p=(2*S,2*S),t
    for _ in range(8):
        yield p
        last,p=p,sub(product(t,p),last)
def directions(q):
    i,j=square_sum(q)
    a,b=i,-j
    for _ in range(2):
        a,b=a*a-b*b,2*a*b
    v=product(d,W[i,j])
    pos=sub(E[i,j],(-v[1],-v[0]))
    neg=sub(E[i,j],v)
    x,y=1,0
    for k,(p,t) in enumerate(zip(newton(pos),newton(neg)),1):
        x,y=x*a-y*b,x*b+y*a
        n=q**k
        must(x*x+y*y==n**4,"unit")
        yield n,sub(p,t),F(2*y,k*n*n),F(2*x,n*n)
N=100000
# Trial division, including every rational split prime up to N.
primes=[p for p in range(5,N+1,4) if all(p%k for k in range(3,isqrt(p)+1,2))]
terms=[row for q in primes if q<=484 for row in directions(q)]
must(len(terms)==352,"powers")
def tails(power):
    # exponent of the root envelope is (power-2)/4.
    a=power-2
    t=weight(N,a)
    rem=up(16*(N+1)*weight(N,a-4)*S,N*(S-t)*(a-4))
    for q in primes:
        k=9 if q<=484 else 1
        t=weight(q,a)
        rem+=up(4*(q+1)*S*t**k,q*k*S**(k-1)*(S-t))
    return rem
def upper(f):
    return up(f.numerator,f.denominator)
def prove(power,r,target,lo,hi):
    # Unscaled local log masses are fixed-point integers, in units of 1/S.
    left=right=lead=0
    tail=tails(power)
    for n,c,v,u in terms:
        if n==target:
            lead=lower(c)*abs(v*(u-r))/(1+abs(r))
        else:
            left+=times(upper(mag(c)*abs(v*(u-r))/(1+abs(r))),weight(n,power))
        right+=times(upper(mag(c)*abs(v)*max(1,abs(u))),weight(n,power))
    must(lead>lo*S,"lead")
    must(4*(right+tail)<S,"log selection")
    rest=F(left+tail,S)*(root(target**power*S**4)+1)/S
    must(rest<hi,"mass")
    print(power,target,"lead > %.9f, other < %.9f"%(float(lead/S)-1e-9,float(rest)+1e-9))
    return dict(fourth_exponent=power,goal=target,slope=str(r),lead_lower=str(lead/S),
                other_upper=str(rest),log_bound_units=right+tail,units=S)
rows=[prove(p,F(322,289),13,F("2.94"),F("2.62")) for p in (9,18)]
rows.append(prove(18,F(-238,169),5,F(".01535"),F(".01555")))
v=F(5,13)**9
must(v*F("2.94")**2>F(".0398")**2 and v*F("2.62")**2<F(".0356")**2,"scale")
must(v*F(".32")**2>F(".001")**2,"low interval")
must(3980*1535-1555*3560>100*(3980+1555),"joint elimination")
data=dict(rows=rows,exact=True)
f=Path("exact.json")
if "--check" in sys.argv:
    must(data==json.loads(f.read_text()),"drift")
else:
    with f.open("x") as out:
        json.dump(data,out,indent=1)
        out.write("\n")
