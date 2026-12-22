"""Public index sets only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import Mat,Q,need,guard,save,load,combinations,eye
A=[1,11,13,17,19,23,29,31]
B=[1,37,41,43,47,53,59,61]
P=[2,3,5,7]
primes=sorted(A[1:]+B[1:]+P)
cells=sorted({i*j*p for i in A for j in B for p in [1]+P})
cal=[4*j for j in B]
test=sorted({p*p*j for p in P[1:] for j in B}|
            {p**h for p in P for h in range(3,6)}|
            {(p*q)**2 for p,q in combinations(P,2)})
need(len(cells)==320 and all(n%(p*p) for n in cells for p in primes),"squarefree")
need(len(test)==42 and not set(test).intersection(cal+cells),"target leak")

def piv(m):
    r,d=m.rref()
    return [next(j for j in range(m.ncols()) if r[i,j]) for i in range(d)]
def ints(m):
    return [[integer(x) for x in row] for row in m.tolist()]
def integer(x):
    n=int(x)
    need(n==x,"noninteger")
    return n
def square(t,coords):
    d=t.nrows()
    r=coords
    w=[]
    for i in range(d):
        w+=r.tolist()
        r=r*t
    return Mat(w)
