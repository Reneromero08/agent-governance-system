"""Infinite Mellin evaluation. All tail errors included.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide an unknown modular weight with finite precision in the complex gas and on its reflection line
OFF-FRAME: known center coordinates, level one spaces, bounded absolute error, arbitrary complex mixtures
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../coprime_return").resolve()))
from source import basis,series
from design import need,save,load,combinations
from flint import acb as C,arb as R,acb_mat as M,ctx
from functools import lru_cache
ctx.prec=384
ctx.threads=1
N=128
weights=[k for k in range(12,95,2) if k!=14]
trio=[84,88,94]
freq=list(range(2,30,2))
tau=2*R.pi()
abc=series(N)
def fmt(x):
    return x.str(15)
def box(x):
    return C(R(0,x),R(0,x))
def check_tail():
    # On |q| = exp(-pi) < 1/20, sum n^m q^n bounded by Eulerian fractions.
    q=R(1)/20
    e=1+240*q*(1+11*q+11*q**2+q**3)/(1-q)**5
    f=1+504*q*(1+57*q+302*q**2+302*q**3+57*q**4+q**5)/(1-q)**7
    delta=q*(24*q/(1-q)).exp()
    need((-R.pi()).exp()<q and e<100 and f<1000 and delta<1,"Cauchy factors")
    # Also cover the independent basis with E4^(3*(d-j)+a).
    need(all(2*a+3*b<=47 for a in range(24) for b in range(16) if 4*a+6*b<=94),"weight")
    need(tau*(N+1)-48>1,"tail")
    return 2*R(10)**47*(-R.pi()*(N+1)).exp()/(1-(-R.pi()).exp())
tail=check_tail()

def integral_table(t):
    # Integrals of exp(-2 pi n y) y^(m-1+it) over y>=1. Step up by parts.
    table=[[] for _ in range(50)]
    for n in range(1,N+1):
        u=C(tau*n)
        s=C(1,t)
        a=u.gamma_upper(s)*u**(-s)
        g=(-u).exp()
        for m in range(1,50):
            table[m].append(a)
            a=(g+C(m,t)*a)/u
    return table

def evaluate(k,delta,t,table,forms):
    m=k//2
    r=m+delta
    s=C(r,t)
    scale=C(tau)**s/s.gamma()
    eps=(-1)**m
    row=[x+eps*y.conjugate() for x,y in zip(table[r],table[m-delta])]
    return [scale*(sum(g[n]*row[n-1] for n in range(1,N+1))+box(tail))*j**m
            for j,g in enumerate(forms,1)]

def matrix_data():
    forms={k:basis(k,abc,N) for k in weights}
    crit={k:[] for k in weights}
    gas={k:[] for k in trio}
    for i,t in enumerate(freq):
        tab=integral_table(t)
        if i<7:
            for k in weights:
                crit[k].append(evaluate(k,0,t,tab,forms[k]))
        for k in trio:
            gas[k].append(evaluate(k,2,t,tab,forms[k]))
    return crit,gas
def ratio(k,t):
    s=C(k//2,t)
    return (-1)**(k//2)*C(tau)**C(0,-2*t)*s.gamma()/s.gamma().conjugate()

def invert(a):
    b=a.inv()
    need(all(x.is_finite() for row in b.tolist() for x in row),"inverse")
    return b
def inf(a):
    return max(sum(abs(x) for x in row).upper() for row in a.tolist())
def lower(x):
    return x.lower()
def upper(x):
    return x.upper()
