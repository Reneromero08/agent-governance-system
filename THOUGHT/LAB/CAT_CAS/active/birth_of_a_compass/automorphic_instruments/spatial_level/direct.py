"""Compute phase blocks from independent exponentials to prevent interval wrapping.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test level descent and separate committed dilation rivals with spatial measurements
OFF-FRAME: holomorphic weight-one congruence cusp forms, common prefix and spatial access
"""
from shared import *
import emitter
from math import isqrt


def theta(z):
    logq=2*R.pi()*C(-z.imag,z.real)
    u=logq.real.exp()
    need(u<1,"disk")
    M=0 if u<R("1e-45") else max(1,int((R(96)/(-logq.real)).upper().ceil().unique_fmpz()))
    need(M<=800000,"direct sum capacity")
    error=(M+1)*u**(M+1)/(1-u)**2
    tail=R(0,error.upper())
    ans=C(tail,tail)
    if M:
        width=isqrt(M)+1
        a=[(logq*j).exp() for j in range(width)]
        b=[(logq*(j*width)).exp() for j in range(width)]
        for n,c in emitter.coefficients(800000 if M>4096 else 4096):
            if n>M:
                break
            h,l=divmod(n,width)
            ans+=c*b[h]*a[l]
    return ans


if __name__=="__main__":
    emitter.theta=theta
    emitter.emit()
