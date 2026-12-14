"""Separate prime fundamentals and subtract predictable powers from anonymous measurements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh joint228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import comb
import numpy as np

from peel227 import HERE, P, DESIGN, SCALE, digest, encoded, grid, lock, mode, need, predict, save
from shared_log import prime
from harmonic224 import harmonic
from neighbors227 import predict as remove

PACKETS = tuple("wave228_"+str(i)+".txt" for i in range(5))
FILES = (*DESIGN,"neighbors227.py","PLAN228.md","joint228.py")
Q = (1,)+tuple(q for q in range(2,212) if prime(q))
HIGH = tuple((j,k) for j,q in enumerate(Q) if q>1 for k in range(2,11) if q**k<=1024)
CASES = {"full":(132,80),"prefix":(132,20),"short":(66,10)}
N = len(P)
need(len(Q)==48 and Q[1:N+1]==P,"Frequency order")


def window(A,m):
    size = A*m
    center = 3*(size-1)
    def count(k):
        return sum((-1)**j*comb(6,j)*comb(k-size*j+5,5) for j in range(k//size+1))
    v = [count(i)*(1 if i==center else 2) for i in range(center,2*center+1)]
    need(min(v)>0 and sum(v)==size**6,"Convolution")
    return np.array([n/size**6 for n in v])


def operators(A,m):
    w = window(A,m)
    t = np.arange(len(w))*(2*np.pi/A)
    x = np.log(Q)
    scale = np.array(Q)**1.4
    factor = 2*scale
    factor[0] = 1
    def H(u):
        return (np.sinc(m*u)/np.sinc(u/A))**6
    def columns(y):
        return (factor[:,None]/2)*(H(x[:,None]-y)+H(x[:,None]+y))
    forward = columns(x)/scale
    B = np.linalg.inv(forward)
    need(np.max(abs(B@forward-np.eye(len(Q))))<1e-11,"Ill-conditioned inverse")
    projection = B@(factor[:,None]*np.cos(x[:,None]*t)*w)
    powers = np.array([Q[j]**k for j,k in HIGH])
    reproject = B@columns(np.log(powers))/powers**1.4
    radius = np.array(Q)**(7/64)
    return projection,reproject,radius+1/radius


def estimate(y,ops):
    projection,reproject,cap = ops
    need(y.shape==(projection.shape[1],) and np.all(np.isfinite(y)),"Transcript")
    linear = projection@y
    def clip(a):
        # The intercept has no higher harmonics and is not a target.
        return np.clip(a,-cap,cap)
    v = clip(linear)
    for _ in range(5):
        h = np.array([harmonic(v[j],k)/k for j,k in HIGH])
        v = clip(linear-reproject@h)
    return dict(linear=linear[1:N+1],joint=v[1:N+1])


def shown(v):
    need(len(v)==N and np.all(np.isfinite(v)),"Nonfinite readout")
    return [format(x,".12f") for x in v]


def baselines(y,g):
    a = predict(y,g)
    v = np.array(list(map(float,a["full"])))
    return dict(raw=a["raw"],peel=a["full"],single=shown(v-remove(v)))


def run(write):
    src = {n:digest(lock(n)) for n in FILES}
    rows = {}
    for label,(A,m) in CASES.items():
        ops = operators(A,m)
        count = ops[0].shape[1]
        if label=="short":
            need(count==1978,"Compressed length")
            direction = np.sign(ops[0][Q.index(149)])
        else:
            g = grid(m)
        for name in PACKETS:
            raw = (HERE/name).read_bytes()
            need(src.setdefault(name,digest(raw))==digest(raw),"Changed packet")
            samples = raw.splitlines()
            need(len(samples)==31678,"Full length")
            y = np.array([int(x)/SCALE for x in samples[::132//A][:count]])
            out = rows.setdefault(name,{})
            for key,d in ((("short",0),("plus",1),("minus",-1)) if label=="short" else ((label,0),)):
                value = y-np.log1p(d*9.999e-6*direction) if d else y
                out[key] = {k:shown(v) for k,v in estimate(value,ops).items()}
                if label!="short":
                    out[key].update(baselines(y,g))
    need(len(set(src[n] for n in PACKETS))==5,"Duplicate packet")
    result = encoded(dict(sources=src,primes=P,coordinates=Q,rows=rows))
    save("joint228.json",result,write)
    print("Joint predictions",digest(result))


if __name__=="__main__":
    run(mode())
