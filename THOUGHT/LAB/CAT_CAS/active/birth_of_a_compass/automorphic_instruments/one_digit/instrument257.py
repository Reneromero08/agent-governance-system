"""Invert finite log magnitudes for all 73 pairs with a shared damped packet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh instrument257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from pathlib import Path
from math import sqrt
from flint import arb,ctx
import numpy as np
from scipy.linalg import cho_factor,cho_solve

from atlas256 import norms,split
from bridge256 import generate,coefficients
from frame257 import SITES,TICKS,ball,RHO,angle
from residual257 import envelope,STEP,HARD
from limits257 import BASE
from grade254 import load,check
from peel227 import need,save,digest,encoded,lock,mode

NS = norms()[1:]
DEPTH = 27
E = BASE/2**DEPTH
PAIRS = {p:z for p,z in split().items() if 5<p and 5*p<=4624}


def repetitions(depth):
    b = BASE/2**depth
    k = 0
    while 2*RHO*F(18,25)**k>b/50:
        k += 1
    return k


def build():
    # Compute phase digits at 160 bits. This avoids feeding an angle
    # several thousand radians long directly to a double-precision trig call.
    ctx.prec,ctx.threads = 160,1
    freqs = [(arb(n)/5).log()*ball(STEP)/2 for n in NS]
    m = len(NS)
    A = np.empty((SITES,m))
    B = np.empty_like(A)
    indices = np.arange(SITES)
    for i in range(0,m,48):
        stop = min(i+48,m)
        z = np.ones((SITES,stop-i),dtype=np.complex128)
        for shift in (0,4,8,12):
            phase = [[-u*(d<<shift) for u in freqs[i:stop]] for d in range(16)]
            tbl = np.array([[complex(float(t.cos()),float(t.sin())) for t in row] for row in phase])
            z *= tbl[(indices>>shift)&15,:]
        A[:,i:stop] = z.real
        B[:,i:stop] = z.imag
    weights = 2*(SITES-indices)/SITES**2
    weights[0] /= 2
    need(weights.sum()==1,"Fejer weights")
    f = np.array(list(map(float,freqs)))
    def K(x):
        return (np.sinc(SITES*x/(2*np.pi))/np.sinc(x/(2*np.pi)))**2
    gram = (K(f[:,None]-f[None,:])+K(f[:,None]+f[None,:]))/2-np.outer(K(f),K(f))
    L = cho_factor(gram)
    upper = envelope()
    # A conservative interior floating cap for each coordinate.
    bounds = np.array([float(upper[F(n,5)])*(1-1e-14) for n in NS])
    return A,B,weights,L,bounds


def signed(p,z):
    f = float
    c,s = map(f,angle((2,1),64))
    d,t = map(f,angle(PAIRS[p],64))
    S = np.clip(z[25]/(2*c),-4,4)
    X = np.sqrt(np.clip((2*z[125]-2*(3-8*c*c)-(6*c*c-1)*S*S)/(2*c*c-1),.04,16))
    D = (s/t)*X*z[p]
    T = (z[5*p]-c*S*z[p])/d
    return np.array([(T+D)/2,(T-D)/2])


def recover(bank,packet):
    # Only public settings and observations. No world tables or weights.
    A,B,w,L,bounds = bank
    def residual(x):
        u,v = A@x,B@x
        mag = .5*np.log1p(2*u+u*u+v*v)
        diff = packet-mag
        return (diff-w@diff)*w[:,None]
    x = np.zeros((A.shape[1],packet.shape[1]))
    saved = digest(packet.tobytes())
    history = []
    for turn in range(repetitions(DEPTH)):
        correction = cho_solve(L,A.T@residual(x))*float(1-RHO**2)
        new = np.clip(x+correction,-bounds[:,None],bounds[:,None])
        diff = np.max(np.linalg.norm(new-x,axis=0))
        history.append(float(diff).hex())
        x = new
        if diff<float(E)/50:
            break
    need(len(history)<repetitions(DEPTH) or diff<float(E)/50,"Numerical stall")
    adjusted = x.copy()
    ids = [NS.index(p*5) for p in HARD]
    adjusted[ids] += 2*A[:,ids].T@residual(x)
    def convert(v):
        y = {n:u*(n/5)**3.5 for n,u in zip(NS,v,strict=True)}
        return {p:signed(p,y) for p in PAIRS}
    need(digest(packet.tobytes())==saved,"Restoration")
    return convert(x),convert(adjusted),history


def test():
    record = load("residual257.json")
    check(record["inputs"])
    need(record["lower"]==record["worst"]==DEPTH,"Target")
    bank = build()
    A,B,w,_,bounds = bank
    # Independent full Gaussian multiplication, including zero patterns,
    # rather than the sparse shortcut of the converse calculation.
    v = generate(257,F(0))
    cases = [v]
    z = PAIRS[733]
    gap = F(30001,10**6)
    for value in (gap,-gap):
        wave = dict.fromkeys(v,F(0))
        wave[2,1],wave[2,-1] = F(1,2),F(-1,2)
        wave[z] = wave[z[0],-z[1]] = value
        cases.append(wave)
    col = []
    for case in cases:
        signal = coefficients(case)
        col.append([float(signal[n]/signal[5])*(5/n)**3.5 for n in NS])
    y = np.array(col).T
    need(np.all(abs(y)<=bounds[:,None]*(1+1e-12)),"Input cap")
    u,v = A@y,B@y
    raw = .5*np.log1p(2*u+u*u+v*v)
    # Source generates an anonymous batch. Errors are deliberately aligned
    # with the hardest sum, in opposing directions on the two close worlds.
    j = NS.index(733*5)
    eps = float(E)
    plus = np.sign(A[:,j])
    squeeze = np.sign(raw[:,1]-raw[:,2])
    diff = np.max(abs(raw[:,1]-raw[:,2]))/2
    need(eps<diff<=2*eps and abs(np.max(abs(y[:,1]-y[:,2]))-abs(y[j,1]-y[j,2]))<1e-23,
         "Lower pair")
    mask = np.column_stack((plus,-squeeze,squeeze))
    gain = np.array([.17,-.25,.09])
    packet = raw+gain+eps*mask*.998
    need(np.max(abs(packet-gain-raw))<=eps,"Simulation error")
    before = digest(packet.tobytes())
    standard,fixed,hist = recover(bank,packet)
    need(digest(packet.tobytes())==before,"Archive")
    rows = []
    for i,case in enumerate(cases):
        truth = {p:np.array([float(case[a,b]),float(case[a,-b])]) for p,(a,b) in PAIRS.items()}
        def errors(est):
            return {p:int(round(max(abs(result[:,i]-truth[p]))*10**12))
                    for p,result in est.items()}
        un,after = errors(standard),errors(fixed)
        rows.append(dict(errors=after,initial=un,order=i,passes=sum(t<=30000000000 for t in after.values()),
                         worst=max(after.values())))
    return dict(rows=rows,iterations=len(hist),sufficient=repetitions(DEPTH),updates=hist,
                half_gap_in_caps=str(round(diff/eps,10)),sample_hash=before,
                sites=SITES,depth=DEPTH,packet_bits=DEPTH*SITES)


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in ("residual257.json","residual257.py",
           "frame257.py","limits257.py","bridge256.py","atlas256.py","transfer252.py")}
    pins["instrument257.py"] = digest(Path(__file__).read_bytes())
    obs = test()
    print(obs["iterations"],obs["sufficient"],obs["half_gap_in_caps"])
    print([(r["worst"],r["passes"],r["initial"][733],r["errors"][733]) for r in obs["rows"]])
    save("instrument257.json",encoded(dict(inputs=pins,**obs)),write)
