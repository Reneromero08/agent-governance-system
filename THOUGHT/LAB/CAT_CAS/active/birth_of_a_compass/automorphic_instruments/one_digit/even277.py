"""Numerical even companion from symmetry alone. No odd data or product constraints.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh joint277.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test a common pairing against independently fitted even modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived 76 levels only, no spectral search
OFF-FRAME: resolves numeric coordinates of a parity pair at a shared spectral parameter
"""
from functools import cache
from math import pi
import numpy as np
from scipy.fft import dctn
from levels240 import Radial
from picard230 import fold, fit


@cache
def modes():
    pairs = [(a,b) for a in range(1,24) for b in range(a+1) if a*a+b*b <= 529]
    a,b = np.array(pairs).T
    return a,b,2*pi*np.hypot(a,b)


def basis(z):
    a,b,_ = modes()
    f = np.arange(24)*2*pi
    u,v = np.cos(np.outer(z.real,f)),np.cos(np.outer(z.imag,f))
    weight = np.where((a==b)|(b==0),2.,4.)
    return weight*(u[:,a]*v[:,b]+u[:,b]*v[:,a])


@cache
def grid(q,h):
    i,j = np.triu_indices(q)
    z = ((i+.5)+1j*(j+.5))/(2*q)
    p,y = fold(z,h)
    return i,j,z,p,y


@cache
def fit_table(h):
    _,_,z,p,y = grid(32,h)
    return basis(z),basis(p),y


def measure(r,targets):
    k = Radial(float(r),288)
    f = modes()[2]
    def system(h):
        raw,refl,y = fit_table(h)
        return raw*(h*k(f*h))-refl*y[:,None]*k(np.outer(y,f))
    A = np.vstack([system(h) for h in (.425,.505)])
    coef = fit(A)
    fit_error = np.linalg.norm(A@coef)/np.linalg.norm(A[:,0])
    a,b = np.array(targets).T
    radial,readings = [],[]
    for q,h in ((80,.137),(93,.177)):
        i,j,_,p,y = grid(q,h)
        w = np.empty((q,q))
        for lo in range(0,len(p),512):
            s = slice(lo,lo+512)
            u = y[s]
            val = ((basis(p[s])*k(np.outer(u,f)))@coef)*u
            w[i[s],j[s]] = w[j[s],i[s]] = val
        # Quarter-torus midpoint averages of cos(a*u) cos(b*v).
        # The same normalization holds on axes and equal indices.
        readings.append(dctn(w,type=2)[a,b]/(4*q*q))
        radial.append(h*k(2*pi*h*np.hypot(a,b)))
    x,y = np.array(radial),np.array(readings)
    den = (x*x).sum(axis=0)
    if not np.all(den>0):
        raise ValueError("radial node")
    c = (x*y).sum(axis=0)/den
    mismatch = np.sqrt(((x*c-y)**2).sum(axis=0)/den).max()
    return c,float(fit_error),float(mismatch),float(np.sqrt(den.min()))
