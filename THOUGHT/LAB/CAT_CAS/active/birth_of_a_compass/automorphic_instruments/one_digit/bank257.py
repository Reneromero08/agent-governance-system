"""Select prices for three targets on a common spectrum before any pilot.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bank257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from functools import cache
from fractions import Fraction as F
from math import pi, log
from pathlib import Path
import numpy as np

from thin256 import allowed,N
from frontier255 import support
from spacing255 import convert
from transfer252 import quant,discover,read,width,root,angle,NOISE,U,P as UNIT,TARGETS
from peel227 import need,encoded,digest,save,mode,lock

PRIMES = {73:(8,3),89:(8,5),97:(9,4)}
TARGETS.update(PRIMES)
SIG = (4,5,6)
STEP = pi/log(73)
RATIOS = tuple(v for v in support() if allowed(v) and v<=128)
POLICIES = ("adjust","span","gap","constant4","constant5","constant6")
ARMS = (*PRIMES,0)


@cache
def bank():
    grid = np.arange(N)*STEP
    H = np.cos(np.outer(grid,.5*np.log(list(map(float,RATIOS)))))
    w = np.kaiser(2*N-1,12)[N-1:]
    w[0] *= .5
    A = np.linalg.pinv(H*np.sqrt(w[:,None]),rcond=1e-10)*np.sqrt(w)
    A -= A.mean(axis=1)[:,None]
    return A


@cache
def rows(p,s):
    need(p in PRIMES and s in SIG,"Instrument")
    taps = tuple(quant(bank()[RATIOS.index(r)]*float(r)**(s/2))
                 for r in (5,25,F(p,5),p))
    V,b = convert(taps)
    need(all(len(v)==N and sum(v)==0 for v in V),"Gain error")
    return V,b


def parts(tape,p,s):
    V,b = rows(p,s)
    return tuple(read(w,tape,k) for w,k in zip(V,b,strict=True))


def point(tape,p,s):
    S,Q,H,G = parts(tape,p,s)
    h,k,l = discover(p,64)
    if 2*Q-S*S<=0:
        return None
    X = root(2*Q-S*S)[0]
    return [round((G/k-l*S*H/(h*k)+sign*X*H/h)*U/2) for sign in (1,-1)]


@cache
def gain(p):
    return p*p/abs(discover(p,64)[1])


def members(p):
    return tuple(PRIMES) if not p else (p,)


@cache
def quote(p,s):
    error = max(width(rows(q,s)[0][3])/(2*abs(discover(q,64)[1])) for q in members(p))
    z = next((i for i in range(21) if error<=F(18,1000)*2**i),None)
    need(z and z>0,"Unsupported quote")
    return z


def propose(p,k,span,small):
    hot = 5*span>6*U
    guard = span**6*max(gain(q) for q in members(p))>F(6*U,5)**6*gain(73)
    if k.startswith("constant"):
        s = int(k[-1])
    elif k=="gap":
        s = 6 if small else 4
    elif k=="span":
        s = 6 if hot else 4
    else:
        need(k=="adjust","Unknown policy")
        s = 6 if hot else 5 if guard else 4
    return s,quote(p,s)


def decide(y):
    need(len(y)==N and y[0]==0,"Pilot")
    a,b,_,_ = parts(y,73,4)
    gap2 = 2*b-a*a
    span = max(y)-min(y)
    out = {str(p):{k:propose(p,k,span,9*gap2<1) for k in POLICIES} for p in ARMS}
    for k in POLICIES:
        need(out["0"][k][0]==max(out[str(p)][k][0] for p in PRIMES),"Joint rule")
    return dict(tape=digest(encoded(y)),span=span,small=9*gap2<1,choices=out)


def check_bank():
    result = {}
    for p,z in PRIMES.items():
        c,t = angle(z,64)
        need(c==discover(p,64)[1] and c*t!=0 and sum(j*j for j in z)==p,"Angles")
        part = result[str(p)] = dict(mode=z,rule=list(map(str,discover(p,64))),settings={})
        for s in SIG:
            g = rows(p,s)[0][-1]
            part["settings"][str(s)] = dict(rows=digest(encoded(rows(p,s))),depth=quote(p,s),
                sum_response=sum(map(abs,g)),sensitivity=str(width(g)/(2*abs(c))))
            for q in PRIMES:
                need(rows(p,s)[0][:2]==rows(q,s)[0][:2],"Different anchors")
    return dict(rows=result,joint=[quote(0,s) for s in SIG],step=str(STEP),unit=UNIT,
                ratios=list(map(str,RATIOS)),sites=N)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in ("thin256.py","frontier255.py","transfer252.py",
                                       "spacing255.py","curiosity251.py","peel227.py")}
    src["bank257.py"] = digest(Path(__file__).read_bytes())
    v = check_bank()
    for p,j in v["rows"].items():
        print(p,[k["depth"] for k in j["settings"].values()])
    save("bank257.json",encoded(dict(inputs=src,**v)),write)
