"""Bound a coupled observer including the shared response to any adversarial 10 ppm report.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bound228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import comb
import json
from flint import arb, arb_mat, ctx

from peel227 import HERE, P, digest, encoded, mode, need, save
from joint228 import Q,HIGH

UNIT = 10**12
A,M = 66,10


def up(x):
    return int((x.upper()*UNIT).ceil().unique_fmpz())


def abs_matrix(m):
    return arb_mat([[abs(m[i,j]) for j in range(m.ncols())] for i in range(m.nrows())])


def response(n):
    if n==1:
        return arb(1)
    v = arb(n).log()
    return ((M*v).sin_pi()/(A*M*(v/A).sin_pi()))**6


def row(p,n):
    diff = arb(1) if p==n else response(arb(n)/p)
    return (diff+response(p*n))*(arb(p)/n)**(arb(7)/5)/(2 if p==1 else 1)


def geometry():
    size = A*M
    middle = 3*(size-1)
    nums = []
    for j in range(middle+1):
        k = middle-j
        n = sum((-1)**i*comb(6,i)*comb(k-size*i+5,5) for i in range(3) if k>=size*i)
        nums.append(n*(2 if j else 1))
    need(len(nums)==1978 and sum(nums)==size**6 and min(nums)>0,"Window")
    w = [arb(n)/size**6 for n in nums]
    F = arb_mat([[row(p,q) for q in Q] for p in Q])
    B = F.inv()
    single = []
    gains = []
    for p in Q:
        f = 2*arb(p).log()/A
        c = (1 if p==1 else 2)*arb(p)**(arb(7)/5)
        gains.append(c/2)
        single.append([c*v*(f*j).cos_pi() for j,v in enumerate(w)])
    R = B*arb_mat(single)
    cols = arb_mat([[row(p,Q[j]**k) for j,k in HIGH] for p in Q])
    return B,R,B*cols,gains


def certificate():
    ctx.prec = 160
    ctx.threads = 1
    # Exhaust the finite inventory independently.
    def prime(n):
        return all(n%j for j in range(2,n))
    need(Q==(1,)+tuple(n for n in range(2,212) if prime(n)),"Primes")
    need({Q[j]**k for j,k in HIGH}=={q**k for q in Q[1:] for k in range(2,11)
                                   if q**k<=1024},"Prime powers")
    B,R,D,gains = geometry()
    aliases = 14*arb(2)**(-arb(174)/7)+14/(arb(2)**24*10**6)+arb(2)/42**6
    need((arb(1024)/211).log()>arb(7)/5 and 66-(arb(211)*2**85).log()>arb(7)/5
         and 66-(arb(211)*2**87).log()>arb(1)/3 and 14*arb(1024)**(-arb(2)/7)<2,
         "Distance argument")
    far = abs_matrix(B)*arb_mat([[u*aliases] for u in gains])
    external = []
    for n in range(212,1025):
        if prime(n):
            external.append(n)
    other = abs_matrix(B*arb_mat([[row(p,n) for n in external] for p in Q]))
    omitted = other*arb_mat([[2*arb(n)**(arb(7)/64)] for n in external])
    rho = [arb(q)**(arb(7)/64) for q in Q]
    cap = [u+1/u for u in rho]
    E = arb_mat(len(Q),len(Q))
    for i,(j,k) in enumerate(HIGH):
        for l in range(1,len(Q)):
            E[l,j] += abs(D[l,i])*k*rho[j]**(k-1)
    noise = [sum(abs(R[i,j]) for j in range(R.ncols()))/99999 for i in range(len(Q))]
    base = [noise[i]+far[i,0]+omitted[i,0] for i in range(len(Q))]
    eps = [2*u for u in cap]
    steps = []
    for _ in range(5):
        z = E*arb_mat([[a] for a in eps])
        eps = [(x+z[i,0]).upper() for i,x in enumerate(base)]
        steps.append([up(x) for x in eps[1:]])
    sign = [1 if R[Q.index(149),j]>0 else -1 for j in range(R.ncols())]
    need(all(sign[j]*R[Q.index(149),j]>0 for j in range(R.ncols())),"Indeterminate sign")
    return dict(unit="1e-12",coordinates=Q[1:],steps=steps,
                base=[up(x) for x in base[1:]],noise=[up(x) for x in noise[1:]],
                far=[up(x) for x in far.entries()[1:]],near=[up(x) for x in omitted.entries()[1:]],
                signs=digest(bytes(x+1 for x in sign)),maxima=[max(row[:len(P)]) for row in steps])


def run(write):
    src = {k:digest((HERE/k).read_bytes()) for k in ("bound228.py","joint228.py","PLAN228.md")}
    d = certificate()
    print(d["maxima"],Q[1+d["steps"][-1].index(d["maxima"][-1])])
    save("bound228.json",encoded(dict(inputs=src,certificate=d)),write)


if __name__=="__main__":
    run(mode())
