"""Apply the sealed prices to raw log packets without access to the generating weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sample259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
import numpy as np
from flint import arb,ctx
from atlas256 import angle
from observer258 import NS,AT,POS,COORD,SCALE,DIR,lift,decode
from peel227 import need,digest

# Input settings are public frequency, clock, and row recipes only.
# All internal times are in the dimensionless spectral coordinate.
BLOCK = 1024


def base(bank,packet):
    A,B,P,limit = bank
    need(packet.dtype==np.int64 and packet.shape[0]==len(A)
         and np.max(packet)<4*SCALE and np.min(packet)>-4*SCALE,"Base clock")
    before = digest(packet.tobytes())
    offset = packet[0].copy()
    packet -= offset
    try:
        raw = packet.astype(float)/SCALE
        x = np.zeros((len(COORD),packet.shape[1]))
        for _ in range(44):
            z = lift(x)
            u,v = A@z,B@z
            diff = raw-.5*np.log1p(2*u+u*u+v*v)
            x = np.clip(x+P@diff,-limit,limit)
        z = lift(x)
        u,v = A@z,B@z
        residual = raw-.5*np.log1p(2*u+u*u+v*v)
        inner,outer = decode(x)
        return z,inner[5][0]-inner[5][1],outer,residual,offset
    finally:
        packet += offset
        need(digest(packet.tobytes())==before,"Base restoration")


def swapped(p,anchor,start,delta):
    factor = float(angle((2,1),64)[1]/angle(DIR[p],64)[1])*(p/5)**3.5
    return np.where(anchor<2.501,start,start+factor*anchor*delta)


def short_row(p,k,bank,lengths):
    A = bank[0]
    n = len(A)
    i = np.arange(n)
    ell = lengths[POS[p]]
    b = 2*n-ell
    w = 2*np.minimum(n-i,min(ell,b))/(ell*b)
    w[0] /= 2
    from math import comb
    y = (2*A[:,AT[p]])**k/comb(k,k//2)
    return w*(y-w@y)


def compact(p,k,fit,bank,lengths):
    _,anchor,old,residual,_ = fit
    delta = short_row(p,k,bank,lengths)@residual
    return swapped(p,anchor,old[p],delta)


def phasors(freq,num,stride):
    # Four bits at a time, so a large real time does not round the phases.
    out = np.ones((num,len(freq)),complex)
    i = np.arange(num)
    for sh in range(0,(num-1).bit_length(),4):
        tbl = [[-w*(stride*(j<<sh)) for w in freq] for j in range(16)]
        table = np.asarray([[complex(float(t.cos()),float(t.sin())) for t in row]
                            for row in tbl])
        out *= table[(i>>sh)&15]
    return out


def extra_bank(p,n):
    ctx.prec,ctx.threads = 160,1
    need(2*n%BLOCK==0 and n<=2**20,"Supplemental resolution")
    freq = [arb.pi()*(arb(q)/5).log()/(arb(p)/5).log() for q in NS]
    # For j=u*BLOCK+v, the phase matrix is an outer product.
    return phasors(freq,2*n//BLOCK,BLOCK),phasors(freq,BLOCK,1)


def render(extra,z):
    # Two small phase banks replace a sites-by-frequencies array.
    A,B = extra
    n = A.shape[0]*BLOCK-1
    logs = np.empty((n,z.shape[1]))
    for i,column in enumerate(z.T):
        waves = (A*column)@B.T
        u,v = waves.ravel()[:n].real,waves.ravel()[:n].imag
        logs[:,i] = .5*np.log1p(2*u+u*u+v*v)
    return logs


def peak_row(n,window,extra):
    # Fejer squared in frequency. Its time weights are the convolution
    # of two centered triangles. Only nonnegative times are purchased.
    j = np.arange(2*n-1)
    def part(x):
        u = x.astype(float)
        return u*(u-1)*(u-2)/6
    tri = (part(2*n+1-j)-4*part(np.maximum(0,n+1-j)))/float(n**4)
    tri *= 2
    tri[0] /= 2
    need(abs(tri.sum()-1)<1e-13 and tri.min()>0,"Convolution")
    row = np.where(j%2,-tri,tri)
    if window:
        need(window==16,"Unregistered taper")
        A,B = extra
        phase = np.outer(A[:,AT[10]],B[:,AT[10]]).ravel()[:-1]**2
        h = np.zeros_like(phase)
        for i in range(15,0,-1):
            h *= phase
            h += i*(16-i)
        row *= np.abs(h)**2/sum((i*(16-i))**2 for i in range(1,16))
    return row-row.sum()*tri


def peak(p,bid,extra,fit,paid):
    z,anchor,old,_,offset = fit
    n = bid["side"]
    need(paid.dtype==np.int64 and paid.shape==(2*n-2,z.shape[1]),"Site charge")
    need(np.abs(paid.astype(float)).max()<4*SCALE,"Range")
    checksum = digest(paid.tobytes())
    paid -= offset
    try:
        raw = np.zeros((len(paid)+1,z.shape[1]))
        raw[1:] = paid.astype(float)/SCALE
        raw -= render(extra,z)
        row = peak_row(n,bid["window"],extra)
        value = swapped(p,anchor,old[p],(row@raw)/float(F(bid["gain"])))
        control = swapped(p,anchor,old[p],peak_row(n,0,extra)@raw) if bid["window"] else None
        return value,control
    finally:
        paid += offset
        need(digest(paid.tobytes())==checksum,"Peak restoration")
