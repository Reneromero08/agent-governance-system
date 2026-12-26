"""Independently sum the intact L-values and verify censored responses and pairings.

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
from flint import fmpz_poly as F
from collections import Counter


def character(q,j):
    g={5:2,7:3,11:2,13:2}[q]
    v=[C(0)]*q
    x=1
    root=C(0,R.pi()*2/(q-1)).exp()**j
    for i in range(q-1):
        v[x]=root**i
        x=x*g%q
    need(all(abs(u).contains(1) for u in v[1:]),"character")
    return v


def phase(N,q,v,k):
    def gauss(w):
        return sum(x*C(0,2*R.pi()*l/q).exp() for l,x in enumerate(w))
    chi=1 if pow((-N)**(k%2),(q-1)//2,q)==1 else -1
    return chi*v[-N%q]*gauss(v)/gauss([x.conjugate() for x in v])


@lru_cache(None)
def coefficients(N,k,H):
    def pent(d):
        a=[1]+[0]*(H-1)
        for l in range(1,isqrt(H)+2):
            for i in (d*l*(3*l-1)//2,d*l*(3*l+1)//2):
                if i<H:
                    a[i]=(-1)**l
        return F(a)
    y=(pent(1)*pent(N)).truncate(H)
    b=F([1])
    for i in range(k):
        b=(b*y).truncate(H)
    return [int(b[l]) for l in range(H)]


@lru_cache(None)
def kernel(N,q,k,index):
    z=tests()[index]
    c=2*R.pi()/R(N*q*q).sqrt()
    H=int((155/c).ceil().unique_fmpz())
    ratio=(-c).exp()*(R(H+2)/(H+1))**2
    err=4*(H+1)**2*(-c*(H+1)).exp()/((c*(H+1)-4)*(1-ratio))
    need(0<err and err<R("1e-50"),"tail")
    def part(s):
        return [(j%q,a*(-s*(j*c).log()).exp()*C(j*c).gamma_upper(s))
                for j,a in enumerate(coefficients(N,k,H),1) if a and j%q]
    return part(z),part(k-z),R(0,err.upper()),(z*c.log()).exp()/z.gamma()


def intact(N,q,k,v,eps,index):
    a,b,e,g=kernel(N,q,k,index)
    return g*(sum(v[j]*w for j,w in a)+eps*sum(v[j].conjugate()*w for j,w in b)+C(e,e))


def grade():
    need(Path("predicted.sha256").exists(),"uncommitted")
    right,leftbank=load("keys")
    laws=load("binding")
    actual=load("truth")
    answers=load("predictions")
    choices=load("choices")
    results=[]
    for i,(N,q,p,j) in enumerate(right):
        k={11:2,5:4,7:3,23:1}[N]
        row=laws[i]
        a=leftbank.index([N,q,p,j])
        b=leftbank.index([N,q,p,q-1-j])
        need([r["left"] for r in choices["laws"][i]]==[b,a],"alias")
        need([row[t] for t in ["left","anti","k","e","h","N","p","degree"]]
             ==[a,True,k,1,0,N*q*q,p,2],"map")
        v=character(q,j)
        eps=phase(N,q,v,k)
        u=coefficients(N,k,p*p)
        ap=v[p%q]*u[p-1]
        a2=v[p*p%q]*u[p*p-1]
        err=[]
        for t,w in zip([row["phase"]]+row["factor"],[eps,C(1),-ap,ap*ap-a2],strict=True):
            z=restore(t)
            need(z.overlaps(w) and abs(z-w)<R("1e-12"),"local data")
            err.append(float(abs(z-w).upper()))
        testscores=[]
        for l,res in enumerate(answers[i]):
            masked=read(actual[a][l])
            full=intact(N,q,k,v,eps,l)
            score={}
            for label,reference in [("parent",full),("masked",masked)]:
                z=restore(res[label])
                need(z.overlaps(reference) and abs(z-reference)<R("1e-9"),label)
                score[label]=float(abs(z-reference).upper())
            score["drop"]=float(abs(restore(res["constant"])-masked).lower())
            score["wrong"]=float(abs(restore(res["masked"])-read(actual[b][l])).lower())
            score["copy"]=float(abs(read(load("new")[i][l])-full).lower())
            testscores.append(score)
        results.append(dict(i=i,N=N,q=q,j=j,p=p,k=k,zero=u[p-1]==0,
                            max_param=max(err),scores=testscores))
        print(i,"verified",flush=True)
    return results


if __name__=="__main__":
    out=grade()
    for key in ("parent","masked","drop","wrong","copy"):
        x=[w[key] for r in out for w in r["scores"]]
        print(key,min(x),max(x),sum(y<1e-9 for y in x))
    print("zero",sum(r["zero"] for r in out),"max parameter",max(r["max_param"] for r in out))
    save("checked",out)
