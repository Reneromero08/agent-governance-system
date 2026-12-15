"""Read one packet with per-coordinate windows and no reference weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh run258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F

import numpy as np
from flint import arb,ctx

from frame257 import ball
from atlas256 import norms,angle,split
from thin258 import H,COORD,ODD,caps,windows
from peel227 import need,digest

NS = norms()[1:]
AT = {q:i for i,q in enumerate(NS)}
IDS = [AT[n] for n in COORD]
POS = {q:i for i,q in enumerate(COORD)}
SCALE = 10**18
DIR = split()


def plan(config):
    ctx.prec,ctx.threads = 192,1
    n = config["sites"]
    need(config["L"]==windows(n) and config["norms"]==COORD
         and config["spacing"]==str(H),"Different sampler")
    w = [ball(H)*(arb(q)/5).log()/2 for q in NS]
    index = np.arange(n)
    A = np.empty((n,len(w)))
    B = np.empty_like(A)
    for start in range(0,len(w),32):
        part = w[start:start+32]
        z = np.ones((n,len(part)),dtype=complex)
        for sh in range(0,16,4):
            table = [[-(u*(j<<sh)) for u in part] for j in range(16)]
            bank = np.array([[complex(float(t.cos()),float(t.sin())) for t in row]
                             for row in table])
            z *= bank[(index>>sh)&15]
        A[:,start:start+len(part)] = z.real
        B[:,start:start+len(part)] = z.imag
    P = np.empty((len(COORD),n))
    for i,(a,k) in enumerate(zip(config["L"],IDS,strict=True)):
        b = 2*n-a
        weight = 2*np.minimum(n-index,min(a,b))/(a*b)
        weight[0] /= 2
        P[i] = 2*weight*(A[:,k]-weight@A[:,k])
    need(np.abs(P.sum(axis=1)).max()<1e-13,"Off-center")
    a,b = caps()
    env = {**a,**b}
    bound = np.array([float(env[F(q,5)]) for q in COORD])[:,None]
    return A,B,P,bound


def lift(x):
    z = np.empty((len(NS),x.shape[1]))
    z[IDS] = x
    z[NS.index(2560)] = x[POS[80]]*(x[POS[160]]-x[POS[40]]/128)
    for k in range(1,9):
        m = [q for q in ODD if q<<k<=4624]
        z[[AT[q<<k] for q in m]] = x[[POS[q] for q in m]]*x[POS[5<<k]]
    return z


def decode(x):
    c,s = map(float,angle((2,1),64))
    y = {q:v*(q/5)**3.5 for q,v in zip(COORD,x,strict=True)}
    S = np.clip(y[25]/(2*c),-4,4)
    X2 = (2*y[125]-2*(3-8*c*c)-(6*c*c-1)*S*S)/(2*c*c-1)
    X = np.sqrt(np.clip(X2,.04,16))
    pairs = {5:np.array([(S+X)/2,(S-X)/2])}
    outer = {}
    for p,z in DIR.items():
        if p==5:
            continue
        d,t = map(float,angle(z,64))
        D = (s/t)*X*y[p]
        if p*5<=4624:
            T = (y[5*p]-c*S*y[p])/d
            pairs[p] = np.array([(T+D)/2,(T-D)/2])
        else:
            outer[p] = D
    return pairs,outer


def observe(bank,packet,rounds):
    A,B,P,bounds = bank
    need(packet.dtype==np.int64 and len(packet)==len(A)
         and np.max(packet)<4*SCALE and np.min(packet)>-4*SCALE,"Tape")
    before = digest(packet.tobytes())
    offset = packet[0].copy()
    packet -= offset
    try:
        raw = packet.astype(float)/SCALE
        x = np.zeros((len(COORD),packet.shape[1]))
        for _ in range(rounds):
            z = lift(x)
            u,v = A@z,B@z
            residual = raw-.5*np.log1p(2*u+u*u+v*v)
            x = np.clip(x+P@residual,-bounds,bounds)
        need(np.isfinite(x).all(),"Nonfinite output")
        return decode(x)
    finally:
        packet += offset
        need(digest(packet.tobytes())==before,"Tape changed")
