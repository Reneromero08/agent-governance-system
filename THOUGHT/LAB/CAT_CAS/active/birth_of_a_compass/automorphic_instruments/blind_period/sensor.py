"""Translate the spatial wave, then integrate both tails on a single grid.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from interface import *
from random import SystemRandom
from collections import Counter

# Balanced products encoded as eta arguments with multiplicity.
PARTS={11:[1,11]*2,5:[1,5]*4,7:[1,7]*3,23:[1,23]}


def roster():
    for N,q,p in [(11,7,2),(11,13,3),(5,7,2),(7,11,3),(23,5,2)]:
        for j in range(1,q-1):
            if 2*j!=q-1:
                yield [N,q,p,j]


def chi(q,j):
    g=next(i for i in range(2,q) if len({pow(i,l,q) for l in range(q-1)})==q-1)
    y=[C(0)]*q
    for l in range(q-1):
        y[pow(g,l,q)]=C(0,2*R.pi()*j*l/(q-1)).exp()
    return y


def sampler(N,q,p,j):
    d=p*q
    chars=chi(q,j)
    w=C.dft([chars[n%q] if n%p else C(0) for n in range(d)])
    # All bases here have exactly two distinct eta arguments.
    k=len(PARTS[N])//2
    def value(y):
        total=C(0)
        for l,u in enumerate(w):
            z=C(R(l)/d,y)
            total+=u*(z.modular_eta()*(N*z).modular_eta())**k
        return total/d
    return value


def integrate(r,sites):
    N,q,p,j=r
    d=q*p
    k=len(PARTS[N])//2
    wave=sampler(*r)
    b=1/(d*R(N).sqrt())
    c=2*R.pi()*b
    a=c*R(1).cos()
    n=0
    while c*(R(n+1)/40).exp()<260:
        n+=1
    v=(R(n+1)/40).exp()
    ratio=(R(8)/40-c*v*((R(1)/40).exp()-1)).exp()
    need(ratio<1 and (1-(-c*v).exp())**3>R(".5"),"discrete")
    tail=16*d**(k+1)*v**8*(-c*v).exp()/(40*(1-ratio))
    boundary=8*d**(k+1)*5040/(a**8*(1-(-a).exp())**3)
    vals=[wave(b*(R(i)/40).exp()) for i in range(n,-n-1,-1)]
    def at(s):
        need(abs(s.real)<=8 and abs(k-s.real)<=8,"strip")
        factor=(s*b.log()).exp()
        alias=2*boundary*abs(s.imag).exp()/((80*R.pi()).exp()-1)
        err=(alias+tail).upper()
        # Direct exponentials avoid repeated rotation of rectangular balls.
        t=sum(x*((n-i)*s/40).exp() for i,x in enumerate(vals))/40
        return factor*(t+C(R(0,err),R(0,err)))*(s*(2*R.pi()).log()).exp()/s.gamma()
    return list(map(at,sites)),len(vals)


def issue(keys,extra):
    channels={}
    total=0
    for N,q,p,j in roster():
        if 2*j>q-1:
            continue
        k=len(PARTS[N])//2
        right=tests() if extra else grid()
        other=[k-s.conjugate() for s in right] if extra else left(right)
        sites=right+other
        answers,n=integrate([N,q,p,j],sites+[s.conjugate() for s in sites])
        total+=n
        for l,vs in [(j,answers[:len(sites)]),(q-1-j,[x.conjugate() for x in answers[len(sites):]])]:
            data=list(map(emit,vs))
            channels[(N,q,p,l)]=(data[:len(right)],data[len(right):])
        print("spatial",N,q,p,j,n,flush=True)
    print("unique log steps",total)
    return [[channels[tuple(r)][i] for r in bank] for i,bank in enumerate(keys)]


if __name__=="__main__":
    if sys.argv[1]=="initial":
        keys=[list(roster()),list(roster())]
        if Path("keys.json").exists():
            keys=load("keys")
            need(all(sorted(bank)==sorted(roster()) for bank in keys),"panel")
        else:
            for bank in keys:
                SystemRandom().shuffle(bank)
            save("keys",keys)
        save("banks",issue(keys,False))
    elif sys.argv[1]=="link":
        right,leftbank=load("keys")
        j=load("choices")["request"]
        y=load("banks")[1][leftbank.index(right[j])][-1][1]
        need(abs(y)>1,"link sign")
        save("bit",1 if y>0 else -1)
    else:
        need(Path("law.sha256").exists(),"unsealed")
        one,two=issue(load("keys"),True)
        save("new",one)
        save("truth",two)
