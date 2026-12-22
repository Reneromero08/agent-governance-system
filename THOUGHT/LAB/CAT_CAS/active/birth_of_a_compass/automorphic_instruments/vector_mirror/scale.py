"""Identify the inversion by shape before measuring a weight.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
guard(["pilots"],"scale")
def shape(row):
    w=read(row,28)
    h=sum(v.real*v.real+v.imag*v.imag for v in w)
    need(h>0,"zero norm")
    return sum(v*v for v in w)/h,h
def solve(pair):
    first,others=pair
    z,h=shape(first)
    hits=[]
    integer=[]
    for n,row in enumerate(others,400):
        w,s=shape(row)
        exponent=(s/h).log()/(R(n)/u()**2).log()
        k=exponent.unique_fmpz()
        if k is not None:
            integer.append([n,int(k)])
        if w.overlaps(z):
            hits.append([n,exponent.str(28,more=True),int(k) if k is not None else None])
    print("same shape",hits,"norm gives an integer",integer)
    return dict(hits=hits,integer=integer,real=len(others))
save("scale",list(map(solve,load("pilots"))))
