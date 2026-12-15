"""Construct zero-sum rows for the actual derivative of a fitted finite wave.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh coarse263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import ceil
from pathlib import Path
import os

import numpy as np
from flint import arb,acb,ctx
from grade254 import load
from contour260 import point,high,Q
from frame257 import ball
from thin258 import COORD,ODD,MAX,H
from posterior260 import U,Z,X,E,N,NS,PRICE,lift,nearest,residuals,tapes
from prices261 import GAMMA,DEFECT,logs
from peel227 import need,digest

P = 1<<22
V = 1<<30
L = 1<<24
AERR = F(3,10**6)
BITS = 1<<22
M = len(NS)
POS = {m:j for j,m in enumerate(NS)}
GET = [POS[m] for m in COORD]
COL = {m:j for j,m in enumerate(COORD)}
DERIVED = sorted(set(range(M))-set(GET))
BLOCK = 128


def arithmetic():
    # Entrywise error in the fixed-point log-magnitude derivative.
    need(M==1267 and len(DERIVED)==647 and N%BLOCK==0,"Dimensions")
    phase = F(1,P)
    need(2*F(1,V)+F(1,V)**2+F(71,100*P)<phase,"Phase price")
    gap = F(62,100)
    diff = F(38,100)*phase+(1+phase)*F(M,2*V)
    need(diff<F(7,10**7) and gap-diff>F(61,100),"Reciprocal")
    inv = F(2,1<<28)
    need(phase/gap+(1+phase)*(diff/(gap*(gap-diff))+inv)+F(1,2*P)<AERR,
         "Jacobian price")
    need(P*V<2**53 and 2*P*2**29<2**62 and (2**29)*2*P<2**53,"Dot product")
    return dict(phase_scale=P,coefficient_scale=V,denominator=L,
                raw_error=str(diff),jacobian=str(AERR))


def phases():
    # The folded sensor has phases exp(-i*t*lambda). Both arrays
    # store the sign-reversed angles so the quotient is unchanged.
    def row(j):
        r = [acb(0,ball(j*H)*ell).exp() for ell in logs()]
        return np.array([[nearest(t.real*V),nearest(t.imag*V)] for t in r],dtype=np.int64)
    local = np.stack([row(j) for j in range(BLOCK)])
    c = np.empty((M,N),dtype=np.int32)
    s = np.empty_like(c)
    unit = V*V//P
    for j in range(0,N,BLOCK):
        a,b = row(j).T
        u,v = local[:,:,0],local[:,:,1]
        c[:,j:j+BLOCK] = ((u*a-v*b+unit//2)//unit).T
        s[:,j:j+BLOCK] = ((u*b+v*a+unit//2)//unit).T
    need(c.max()<=P and c.min()>=-P and s.max()<=P and s.min()>=-P,"Phase range")
    return c,s


def records(depth):
    need(depth in (24,27),"Depth")
    if depth==24:
        data = load("pilot262.json")
        src = load("scout262.json")["rows"][:76]
        path = Path(os.environ["TMPDIR"])/"pilot262.i8"
        need(not path.is_symlink(),"Tape")
        packet = np.fromfile(path,"<i8").reshape(N,76)
        need(digest(packet.tobytes())==load("pack262.json")["coarse"],"Pilot")
        fits = data["rows"][:76]
        charge = fits
    else:
        fits = load("posterior260.json")["rows"]
        data = load("fine262.json")
        src = [t["refit"] for t in data["rows"]]
        charge = [t["charge"] for t in data["rows"]]
        packet = tapes()
    need(len(src)==len(fits)==len(charge)==76,"Packet count")
    before = digest(packet.tobytes())
    # Recompute residuals from charged perturbed readings. Carry
    # only centered integers forward. Never use an estimated gain.
    resid = np.empty_like(packet)
    for i,a,y in residuals(packet,[lift(t["x"]) for t in fits],Z):
        resid[i:i+len(y)] = y
    for t,s,b,col,z in zip(fits,src,charge,packet.T,resid.T,strict=True):
        need(t["input"]==s["input"]==digest(col.tobytes()),"Identity")
        need(int(z.max())-int(z.min())+12<=2*b["raw"],"Raw half-span")
        need(F(b["gamma"])<=GAMMA*2**(27-depth) and b["over"] is False,"Price scale")
    # Explicit reversible translation to the first residual as origin.
    top = resid[0].copy()
    old = digest(resid.tobytes())
    resid -= top
    centered = resid.copy()
    resid += top
    need(digest(packet.tobytes())==before and digest(resid.tobytes())==old and np.array_equal(resid-top,centered),
         "Restore")
    return fits,src,charge,centered.T.copy(),before


def jacobian(grid,x):
    c,s = grid
    z = lift(x)
    b = np.array([(t*V+Z//2)//Z for t in z],dtype=np.float64)
    need(np.abs(b).sum()<V,"Fixed coefficients")
    # Integer sums satisfy the absolute product bound P*V<2^53.
    re = (b@c).astype(np.int64)+P*V
    im = (b@s).astype(np.int64)
    def inverse(i,j):
        p = i*i+j*j
        return (i*(V*P<<28)+p//2)//p,(j*(V*P<<28)+p//2)//p
    a,b = np.array([inverse(i,j) for i,j in zip(re.tolist(),im.tolist(),strict=True)],
                   dtype=np.int64).T
    need(max(abs(a).max(),abs(b).max())<2**29,"Reciprocal range")
    out = np.empty_like(c)
    for j in range(0,M,BLOCK):
        part = slice(j,j+BLOCK)
        out[part] = (c[part]*a+s[part]*b+(1<<27))>>28
    need(out.max()<2*P and out.min()>-2*P,"Jacobian range")
    return out


def products():
    for m in ODD:
        for k in range(1,9):
            if m<<k<=MAX:
                yield POS[m<<k],COL[m],COL[5<<k],F(1)
    yield POS[2560],COL[80],COL[160],F(1)
    yield POS[2560],COL[80],COL[40],F(-1,128)


TERMS = tuple(products())


def limits(x,cap):
    # Separate Tu, the quadratic product change and the allowed
    # unstructured defect. cap bounds the 620 free differences.
    need({t[0] for t in TERMS}==set(DERIVED),"Lift support")
    quad = [arb(0) for _ in NS]
    mass = sum(cap)+ball(DEFECT)
    for k,i,j,t in TERMS:
        c = ball(abs(t))
        q = c*cap[i]*cap[j]
        quad[k] += q
        mass += q+c*(abs(x[i])*cap[j]+abs(x[j])*cap[i])
    u = mass*100/62
    need(u<arb(1)/10**7,"Log domain")
    return quad,mass,u*u/(2*(1-u))


def pull(w,x):
    t = [w[i] for i in GET]
    for k,i,j,r in TERMS:
        v = w[k]*ball(r)
        t[i] += x[j]*v
        t[j] += x[i]*v
    return t


def transfer(A,x,values):
    # This floating solver only proposes rows. The verifier uses
    # integer rows, never an assumed inverse or singular value.
    m = A[GET].astype(np.float64)
    for k,i,j,r in TERMS:
        m[i] += float(r)*float(x[j])*A[k]
        m[j] += float(r)*float(x[i])*A[k]
    m /= P
    m -= m.mean(axis=1,keepdims=True)
    b = np.array([[complex(z) for z in pull(v,x)] for v in values])
    rhs = np.vstack((b.real,b.imag))
    w = np.linalg.solve(m@m.T,rhs.T).T@m
    need(np.all(np.isfinite(w)),"Solver")
    w -= w.mean(axis=1,keepdims=True)
    unit = max(1,ceil(L*np.abs(w).sum(axis=1).max()/2**28))
    # All rows share a scale. Undo the rounding residue at site 0.
    a = np.rint(w*(L/unit)).astype(np.int64)
    offset = a.sum(axis=1).copy()
    a[:,0] -= offset
    need(np.all(a.sum(axis=1)==0) and np.max(abs(a).sum(axis=1))<2**29,"Zero sum")
    # Bounded integer products in a binary64 dot, including every
    # partial sum. No approximate factors enter the certificate.
    adj = (a.astype(np.float64)@A.T.astype(np.float64)).astype(np.int64)
    return a,unit,offset,adj
