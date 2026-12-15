"""Learn invariant coordinates from a local recurrence and price their observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh curiosity251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

from fractions import Fraction as F
from functools import cache
from itertools import product
import math

import numpy as np

SCALE = 10**12
NOISE = 9500000  # ticks of log amplitude
TOL = .03
RADII = (5, 4)
R = 68


def cheb(x, k):
    """U_k(x/2) from the local Hecke recurrence."""
    p, q = 0, 1
    for _ in range(k):
        p, q = q, x*q-p
    return q


def cosine(n):
    # cos(4 arg(2+i)) = -7/25
    p, q = F(1), F(-7, 25)
    for _ in range(n//4):
        p, q = q, -F(14, 25)*q-p
    return p


def local(a, b, c, depth=3):
    """Formal log at the norm ratios 5^k. No wave or grading data."""
    f, z = [F(1)], [F(0)]
    for k in range(1, depth+1):
        s = F(0)
        for j in range((k+2)//2):
            i = k+1-j
            det = cheb(a, i)*cheb(b, j)-cheb(a, j)*cheb(b, i)
            s += cheb(2*c, i-j-1)*F(det, a-b)
        f.append(s)
        z.append(s-sum((j*z[j]*f[k-j] for j in range(1,k)), F(0))/k)
    return z[1:]


@cache
def learn(n):
    """Fit one symmetric power per line, then reject aliases on extra probes."""
    pairs = [(a,b) for a,b in product(range(-2,3), repeat=2) if a>b]
    rows = [local(a,b,cosine(n)) for a,b in pairs]
    out = {}
    for k, line in enumerate(zip(*rows), 1):
        for d in (1,2,3):
            u = [a**d+b**d for a,b in pairs]
            if u[1] == u[0]:
                continue
            slope = (line[1]-line[0])/(u[1]-u[0])
            shift = line[0]-slope*u[0]
            if slope and all(slope*x+shift == y for x,y in zip(u,line,strict=True)):
                out[d] = (k,slope,shift)
    return out


@cache
def menu():
    # First two moments identify two unordered roots. Price error in their
    # discriminant using |sum|<=4 and penalize weak leading response.
    options = {}
    for n in range(4,25,4):
        response = math.sqrt(1-float(cosine(n))**2)
        fit = learn(n)
        if response < .5 or not {1,2} <= fit.keys():
            continue
        prices = [5**(k*RADII[0]/2)/abs(float(s)) for k,s,_ in (fit[1],fit[2])]
        options[n] = (8*prices[0]+2*prices[1])/response
    return options


def choice():
    return min(menu(), key=menu().get)


def support():
    # Frequencies of log(1+tail) are products of norm ratios. A power
    # of depth seven already has ratio >=128, outside this local design.
    atoms = {F(a*a+b*b,5) for a in range(2,18) for b in range(1,a)
             if 5 < a*a+b*b <= 320}
    p = {F(1)}
    for _ in range(6):
        p |= {x*y for x in p for y in atoms if x*y<=64}
    return np.array(sorted(map(float,p)))


@cache
def projector(count):
    x = support()
    freq = .5*np.log(x)
    t = np.arange(count)
    basis = np.cos(np.outer(freq,t))
    w = np.kaiser(2*count-1,17)[count-1:]
    w[0] *= .5
    mat = []
    for r in (2,5,25):
        nearby = (x==1) | (abs(freq-.5*math.log(r)) < 19/count)
        B = basis[nearby].T
        j = int(np.flatnonzero(x[nearby]==r)[0])
        a = np.linalg.pinv(B*np.sqrt(w[:,None]), rcond=1e-10)[j]*np.sqrt(w)
        a -= a.sum()/count
        mat.append(a)
    A = np.array(mat)
    # Unit-nuisance leakage proxy, not an infinite-series bound.
    leak = [float(np.sum(abs(basis@a-(x==r))*(x/r)**(-2.5)))
            for a,r in zip(A,(2,5,25),strict=True)]
    return A, leak


BUDGETS = (256,384,512,768,1024,1536)


@cache
def budget():
    for count in BUDGETS:
        a,b = projector(count)
        if abs(a).sum(axis=1).max() <= 2.5 and max(b)<1e-4:
            return count
    raise ValueError("No available design")


def weights(sigma, n):
    fit = learn(n)
    d = (-1)**(n//4)*2**(sigma/2)
    factors, shifts = [d], [0.]
    for i in (1,2):
        k,s,h = fit[i]
        if k != i:
            raise ArithmeticError("Unrecognized harmonic")
        factors.append(5**(k*sigma/2)/float(s))
        shifts.append(float(-h/s))
    A = projector(budget())[0]
    return A*np.array(factors)[:,None], np.array(shifts)


def feature(row, sigma, n, stress):
    W, b = weights(sigma,n)
    y = np.asarray(row,dtype=np.int64)
    y = y-y[0] + stress*NOISE*np.sign(W[2]).astype(np.int64)
    y = (y-y[0])/SCALE
    return W@y+b, abs(W).sum(axis=1)*NOISE/SCALE


def decode(z, e):
    """Conservative conditional radii for independently bounded moment errors."""
    d,s,q = z
    u,v,w = e
    g = 2*q-s*s
    change = 2*w+2*abs(s)*v+v*v
    if g+change<0:
        return None, math.inf
    l,h = math.sqrt(max(0,g-change)), math.sqrt(max(0,g+change))
    mid = (l+h)/2
    return [d,(s-mid)/2,(s+mid)/2], max(u, v/2+(h-l)/4)


def inspect(read, stress=0):
    """Ask only for the current pass. No reference data or IDs are available."""
    history = []
    for sigma in RADII:
        z,e = feature(read(sigma),sigma,choice(),stress)
        raw,_ = decode(z,np.zeros(3))
        # A small predeclared reserve for finite-window and solver leakage.
        # It is a testable allowance, not a uniform certificate.
        est,rad = decode(z,e+.0005)
        history.append(dict(sigma=sigma,moments=list(z),raw=raw,
                            prediction=est,radius=rad if est is not None else None))
        if est is not None and rad<=TOL:
            break
    return history


if __name__=="__main__":
    print("Menu",menu(),"choice",choice(),learn(choice()))
    print("Budget",budget(),"projection proxy",projector(budget())[1])
    for sigma in RADII:
        print("Log noise response",sigma,abs(weights(sigma,choice())[0]).sum(axis=1)*NOISE/SCALE)
