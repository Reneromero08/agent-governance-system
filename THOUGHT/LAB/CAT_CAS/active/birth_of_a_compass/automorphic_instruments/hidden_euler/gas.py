"""Predict local weights, all coefficients and critical values from the anonymous modes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model
"""
from base import *
from hashlib import sha256
S=C(".5","1.25")
PI=R.pi()


def error(r):
    b=R(0,r.upper())
    return C(b,b)


def cosines(h):
    return [(2*PI*k/h).cos() for k in range(h//2+1)]


def package(z):
    return [x.str(36,more=True) for x in (z.real,z.imag)]


def steps():
    spf=[0]*(N+1)
    for i,p in enumerate(P):
        for n in range(p,N+1,p):
            if not spf[n]:
                spf[n]=p
    return [(n,spf[n],n//spf[n],0 if n%spf[n]**2 else n//spf[n]**2)
            for n in range(2,N+1)]


RULE=steps()


def coeff(row,r,cs):
    table=[R(0),R(1)]+[None]*(N-1)
    delta={}
    for p,g,k in zip(P,r["rootlinks"],r["degree"],strict=True):
        table[p]=k*cs[row[g]] if k else R(0)
        delta[p]=k-1
    for n,p,m,t in RULE:
        if m==1:
            continue
        v=table[p]*table[m]
        table[n]=v-delta[p]*table[t] if t else v
    return table


def digest(values):
    return sha256(",".join(str(round(float(t.mid())*10**10)) for t in values).encode()).hexdigest()


def kernel(d):
    rate=2*PI/R(d).sqrt()
    ratio=(-rate).exp()
    budget=2*ratio**(N+1)/(rate*(1-ratio))
    need(budget<R("1e-14"),"tail")
    K=[]
    for n in range(1,N+1):
        z=C(n*rate)
        # Real part of the two reflected terms at unit splitting height.
        K.append(2*(z.gamma_upper(S)*z**(-S)).real)
    return K,budget,rate**S/S.gamma()


def values(law,r):
    h=law["total"]
    cs=cosines(h)
    K,budget,fac=kernel(r["d"])
    pole=(h*(1/(S-1)-1/S)/2).real
    out=[]
    for j,row in enumerate(law["phase"]):
        a=coeff(row,r,cs)
        t=sum(x*y for x,y in zip(K,a[1:],strict=True))
        if j==0:
            t+=pole
        out.append([digest(a),package(fac*(C(t)+error(budget)))])
    return out


if __name__=="__main__":
    guard(["basis","extension"],"gas")
    data=[]
    for law,r in zip(load("basis"),load("extension"),strict=True):
        results=values(law,r)
        data.append(results)
        print(len(results),"forecast",flush=True)
    save("gas",data)
