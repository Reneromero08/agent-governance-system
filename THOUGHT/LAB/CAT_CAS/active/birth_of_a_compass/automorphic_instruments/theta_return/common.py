"""Shared arithmetic and file contracts. No spectral data.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import get,record,need,protect,arb,acb,ctx
from flint import arb_mat,acb_mat
ctx.prec,ctx.threads=2304,1
pi=arb.pi()
mesh=10**340
tiny=arb("1e-90")
tol=arb("1e-22")

def grid(m):
    return [1+arb(j)/(2*m+1) for j in range(1,2*m+1)]

def new():
    return [arb(9)/4,arb(17)/7,arb(11)/4]

def points():
    return [acb(".5","1.37"),acb(".33",3)]

def observation(n):
    return arb(n,2)/mesh

def columns(a):
    return arb_mat([[observation(n) for n in row] for row in a]).transpose()

def pack(a,digits=150):
    t=a.str(digits)
    need(arb(t).contains(a),"round trip")
    return t

def complex_box(a):
    return [pack(a.real,80),pack(a.imag,80)]

def value(z):
    return acb(arb(z[0]),arb(z[1]))

def boxmat(M):
    return [[pack(x) for x in row] for row in M.tolist()]

def unpackmat(T):
    return arb_mat([[arb(v) for v in row] for row in T])

def maximum(M):
    return max(abs(t).upper() for t in M.entries())

def step(y,k):
    return y.sqrt()**k

def take(M,rows):
    return type(M)([[M[i,j] for j in range(M.ncols())] for i in rows])

def infer(row,X,answers):
    typ=type(X)
    B=typ(unpackmat(row["B"]))
    if not row["ask"]:
        return B*X
    V=typ(unpackmat(row["V"]))
    return B*X+V*answers
