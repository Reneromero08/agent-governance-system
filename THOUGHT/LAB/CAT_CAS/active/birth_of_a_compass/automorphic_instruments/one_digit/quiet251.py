"""Select a second instrument by penalizing the other split-prime harmonics.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh quiet251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

from functools import cache
from math import atan, isqrt, log, sin

import numpy as np

from curiosity251 import NOISE, R, SCALE, budget, choice, decode, support, weights


def prime(p):
    return p>1 and all(p%j for j in range(2,isqrt(p)+1))


@cache
def compete():
    # No candidate-specific coefficients. Count the response to each other
    # split prime at sigma=4 once, in the same units as the leading term.
    mask = [(a*a+b*b,atan(b/a)) for a in range(2,R+1) for b in range(1,a)
            if 5<a*a+b*b<=R*R and prime(a*a+b*b)]
    menu = {}
    for n in range(4,129,4):
        lead = abs(sin(n*atan(.5)))
        if lead<.5:
            continue
        e = abs(weights(4,n)[0]).sum(axis=1)*NOISE/SCALE
        if e[1]>.003 or e[2]>.03:
            continue
        menu[n] = sum(abs(sin(n*t)/lead)*(5/p)**2 for p,t in mask)
    return menu


def quiet():
    return min(compete(),key=compete().get)


@cache
def dense(sigma,n):
    # Midpoint insertion, same span and same list of nuisance lines.
    t = np.arange(2*budget()-1)/2
    x = support()
    f = .5*np.log(x)
    w = np.kaiser(2*len(t)-1,17)[len(t)-1:]
    w[0] *= .5
    old,b = weights(sigma,n)
    rows = []
    for r,a in zip((2,5,25),old,strict=True):
        ok = (x==1) | (abs(f-.5*log(r))<19/budget())
        H = np.cos(np.outer(t,f[ok]))
        pos = int(np.flatnonzero(x[ok]==r)[0])
        v = np.linalg.pinv(H*np.sqrt(w[:,None]),rcond=1e-10)[pos]*np.sqrt(w)
        factor = a @ H[::2,pos]
        rows.append((v-v.mean())*factor)
    return np.array(rows),b


def estimate(ticks,sigma,n,fine,stress):
    A,b = dense(sigma,n) if fine else weights(sigma,n)
    y = np.asarray(ticks,dtype=np.int64)
    y = y-y[0]+stress*NOISE*np.sign(A[2]).astype(np.int64)
    z = A@((y-y[0])/SCALE)+b
    err = abs(A).sum(axis=1)*NOISE/SCALE
    raw,_ = decode(z,np.zeros(3))
    estimate,r = decode(z,err+.0005)
    return dict(raw=raw,moments=list(z),prediction=estimate,
                radius=r if estimate is not None else None,paid=len(y))


def designs():
    return [(n,s) for n in (choice(),quiet()) for s in (4,5)]


if __name__=="__main__":
    print("Selected",quiet(),"from",compete())
