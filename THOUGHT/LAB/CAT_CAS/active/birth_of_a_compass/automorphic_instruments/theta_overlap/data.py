"""Reading contract. Matrices have one row per channel and two real columns per argument.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compare incomplete spatial waves and complex gas across different arithmetic levels
OFF-FRAME: odd theta systems, calibrated norms, completed gas, signed coordinates, common spectral arguments
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../theta_return").resolve()))
from common import *
from hashlib import sha256
import json
ctx.prec=672
den=10**110
eps=arb("1e-45")

def points(test):
    if test:
        return [acb(".5",".91"),acb(".18",7),acb(".79",13)]
    return [acb(".5",arb(3*j)/2) for j in range(1,25)]

def stamp(x):
    z=x*den
    m=int(z.mid().floor().unique_fmpz())
    need(abs(z-m)<2,"output precision")
    return m

def packet(rows):
    return [[stamp(t) for z in row for t in [z.real,z.imag]] for row in rows]

def openmat(rows):
    return arb_mat([[arb(x,2)/den for x in row] for row in rows])

def stack(X,Y):
    return arb_mat(X.tolist()+Y.tolist())

def restrict(M,rows,cols):
    return arb_mat([[M[i,j] for j in cols] for i in rows])

def row(M,i):
    return take(M,[i])

def energy(M):
    return (M*M.transpose())[0,0]

def control(t):
    if abs(t)<tol:
        return True
    need(abs(t)>tol,"unresolved tolerance")
    return False
