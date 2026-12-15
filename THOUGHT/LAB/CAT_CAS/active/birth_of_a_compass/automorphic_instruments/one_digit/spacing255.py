"""Select a sampling interval from four frequency responses without a single wave.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh spacing255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from functools import cache
from math import exp,log,pi
from pathlib import Path
import numpy as np

from curiosity251 import learn
from guard254 import choose
from transfer252 import support,P as UNIT,U,NOISE,quant,moments,line
from peel227 import digest,encoded,mode,need,save,lock

P = 53
N = 1535
R = (5,25,P/5,P)
X = support()
MENU = {"half":.5,"short":.75,"quarter":pi/log(P),"seven":.875,
        "one":1.,"wide":1.125,"edge":2*pi/log(P)}
BETA = (8,12,16,20)


def ratios(step):
    # Include the exact reflected image of each desired frequency,
    # even when the first image is far above the synthetic mesh.
    image = [exp(4*pi/step)/r for r in R]
    return np.unique(np.r_[np.geomspace(64,8192,4097),image])


def rows(M,beta):
    w = np.kaiser(2*N-1,beta)[N-1:]
    w[0] *= .5
    A = np.linalg.pinv(M*np.sqrt(w[:,None]),rcond=1e-7)*np.sqrt(w)
    A -= A.mean(axis=1)[:,None]
    return tuple(quant(A[list(X).index(r)]*r**2) for r in R)


def measure(t,k,beta,vectors,M,outer,Z):
    W = np.array(vectors,dtype=float)/UNIT
    leakage = np.abs((W@M)/X**2 - (X[None,:]==np.array(R)[:,None])).sum(axis=1)
    peaks = np.abs(W@outer)
    outside = np.max(peaks,axis=1)
    noise = np.sum(abs(W),axis=1)*NOISE/U
    # Score in undamped log-line units. This is a proxy, not a tail bound.
    bias = 2*leakage + 64*outside
    score = sum(noise+bias)
    return dict(name=k,beta=beta,step=str(MENU[k]),end=float(t[-1]*2),
                score=round(float(score)*U),response=[
                    dict(r=r,noise=round(float(a)*U),modeled=round(float(b)*U),
                         outside=round(float(c)*U),peak=float(Z[j]))
                    for r,a,b,c,j in zip(R,noise,leakage,outside,peaks.argmax(axis=1),strict=True)])


def convert(vectors):
    k1,k2 = learn(64)[1],learn(64)[2]
    need(k1[0]==1 and k2[0]==2,"Moment lines")
    u,v,f,g = vectors
    def rescale(w,s):
        a = [round(i/s) for i in w]
        a[0] = -sum(a[1:])
        return tuple(a)
    return ((rescale(u,k1[1]),rescale(v,k2[1]),f,g),
            (round(-k1[2]*UNIT/k1[1]),round(-k2[2]*UNIT/k2[1]),0,0))


@cache
def select():
    survey = []
    best = None
    for k,step in MENU.items():
        t = np.arange(N)*step/2
        M = np.cos(np.outer(t,np.log(X)))
        Z = ratios(step)
        outer = np.cos(np.outer(t,np.log(Z)))/Z**2
        for beta in BETA:
            w = rows(M,beta)
            spec = measure(t,k,beta,w,M,outer,Z)
            survey.append(spec)
            if best is None or spec["score"]<best[0]["score"]:
                best = spec,w
    spec,w = best
    edge = min((v for v in survey if v["name"]=="edge"),key=lambda v:v["score"])
    t = np.arange(N)*MENU["edge"]/2
    u = rows(np.cos(np.outer(t,np.log(X))),edge["beta"])
    need(len(survey)==28,"Incomplete synthetic comparison")
    return dict(chosen=spec,edge=edge,survey=survey),{"selected":convert(w),"edge":convert(u)}


@cache
def previous():
    # choose() displays a diagnostic on the unregularized inverse in
    # int64 ticks. Use Python integers for that display at norm 53.
    from guard254 import inspect, metrics,GRID,TEST
    import guard254
    def unbounded(w,p):
        a = np.asarray(w,dtype=float)/UNIT
        return dict(ticks=[round(float(t)*U) for t in metrics(a[None,:],p)[0]],
                    peak=float(GRID[np.argmax(abs(a@TEST))]),hash=digest(encoded(w)))
    guard254.inspect = unbounded
    try:
        w,spec = choose(P)
    finally:
        guard254.inspect = inspect
    (a,b),(c,d) = moments()
    return ((a,c,line(P/5),w),(b,d,0,0)),spec


if __name__=="__main__":
    writing = mode()
    survey,design = select()
    old,prior = previous()
    print("Selected",survey["chosen"],"Edge",survey["edge"])
    print("Old",prior["chosen"])
    for k in MENU:
        print(k,min(v["score"] for v in survey["survey"] if v["name"]==k)/U)
    pins = {f:digest(lock(f)) for f in ("guard254.py","transfer252.py","curiosity251.py",
                                        "quiet251.py","repair253.py")}
    pins["spacing255.py"] = digest(Path(__file__).read_bytes())
    rec = dict(inputs=pins,prior=prior,scale=U,**survey,
               row_digests={k:digest(encoded(v)) for k,v in dict(design,old=old).items()})
    save("spacing255.json",encoded(rec),writing)
