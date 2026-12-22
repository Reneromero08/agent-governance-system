"""Spatial acquisition conventions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *
from source import table,reps
from itertools import product,combinations
from math import factorial
ctx.prec=480
pi=arb.pi()
paths="../picard_pair/even ../picard_mixture/second ../picard_unpaired/cosine ../picard_clock/fourth ../picard_completion/even ../picard_twist/even ../picard_registration/even".split()
hs=list(range(0,17,4))
S=[82,84,86,88]
grid=list(product(range(3),repeat=2))
idx=range(96,257)
Y=[(arb(j)/64).exp() for j in idx]
def c(x):
    return 2 if x%3==0 else -1
masks=[[c(a)+c(b) for a,b in grid],[c(a)*c(b) for a,b in grid]]
def mult(h):
    return (-1)**(h//4)*2**(h//2)
def H(k,r):
    return (pi*r/2).exp()*abs(acb(arb(k)/2,r/2).gamma())**2/(4*pi**k)
def integer(x):
    return int(x.mid().round().unique_fmpz()) if hasattr(x,"round") else int((x.mid()+arb(1)/2).floor().unique_fmpz())
def ceil(x):
    return int(x.upper().ceil().unique_fmpz())
def ball(x):
    return arb(0,arb(x).upper())
def centers():
    return get("../picard_tail301/centers301")[:7]
def dft(row,mask):
    return sum(x*y for x,y in zip(row,mask))/arb(9)
def packet(i,h):
    return str(i)+"."+str(h)
