"""Grade the sealed decisions with independent coefficient and Mellin calculations.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space
OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles
"""
import sys,json
from pathlib import Path
from functools import cache
from itertools import combinations
from hashlib import sha256
from flint import arb,acb,ctx,arb_mat,acb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"blind_concurrence"))
import compass as C
from observe import read,save,guard,need,signal
ctx.prec=212

import check as V
from collections import Counter
from math import prod
ctx.prec=242
P=[2,3,5,7,11,13,17]
T=[4,14,26,9,34]


def roster():
    sources=[[(11,5,1),(1,13,-4)],[(14,5,-1),(11,13,4)],[(1,13,4),(14,13,-4)]]
    out=[]
    for pair,p in zip(sources,[2,3,5]):
        for j,d in enumerate([6,10,11,12,13,14,15,16]):
            for sign in (1,-1):
                r=d//2-int(d%2==0 and sign<0)
                for alt in range(2 if r>=6 else 1):
                    out.append([*pair[j%2],p,d,sign,alt])
    return out


def coefficients(p,d,sign,alt):
    h=d//2
    c=[arb(0)]*(d+1)
    for j in range(1,h+1):
        c[j]=arb((1+j%5)*(1-2*(j%2)))/13
        c[d-j]=sign*c[j]
    if d%2==0 and sign<0:
        c[h]=arb(0)
    c[0],c[d]=arb(1),arb(sign)
    if alt:
        # Independent product in z. A root x contributes [1,-x,1].
        a=[arb(0),arb(1)/8]
        factors=[[1,-2*(arb(t)*arb(p).log()/10).cos(),1] for t in T]
        if d%2:
            factors.append([1,sign])
        elif sign<0:
            factors.append([-1,0,1])
        while len(a)+sum(len(g)-1 for g in factors)<d:
            factors.append([1,0,1])
        for g in factors:
            x=[arb(0)]*(len(a)+len(g)-1)
            for i,v in enumerate(a):
                for j,w in enumerate(g):
                    x[i+j]+=v*w
            a=x
        need(len(a)==d and abs(a[1]).contains(arb(1)/8),"support")
        for j,v in enumerate(a):
            c[j]+=v
    need(all(v.overlaps(sign*w) for v,w in zip(c,reversed(c))),"sign")
    return c


def ordinate(p,j):
    if j<5:
        return acb(arb(1)/2,arb(T[j])/10)
    return acb(arb(1)/(4 if j>=21 else 2),arb.pi()*(2*((j-5)%16)+1)/(32*arb(p).log()))


@cache
def base(key,p,j):
    V.points.append(ordinate(p,j) if j!=-1 else acb(arb(79)/100,arb(203)/100))
    return V.completed(*key,len(V.points)-1)


@cache
def wave(key,h,exclude=0):
    a,k,_=V.independent(*key)
    y=arb(h)/32
    logw=acb(-2*arb.pi()*y,2*arb.pi()*h*137/1000)
    w=logw.exp()
    limit=max(16,2700//h)
    f=acb(0)
    for i in reversed(range(1,limit)):
        term=a[i]*arb(i)**(arb(k-1)/2) if not exclude or i%exclude else 0
        f+=term*(i*logw).exp()
    ratio=abs(w)*(arb(limit+1)/limit)**7
    need(ratio<1,"tail")
    e=arb(0,(limit**7*abs(w)**limit/(1-ratio)).upper())
    return (f+acb(e,e))*y**(k//2)


def polynomial(c,z):
    a=acb(0)
    for x in reversed(c):
        a=a*z+x
    return a


def rank(p,indices):
    roots=[]
    for j in indices:
        z=acb(p)**(arb(1)/2-ordinate(p,j))
        x=z+1/z
        need(abs(z*z-1)>0,"forced symmetry zero")
        roots.append(x)
        if j>=21:
            roots.append(x.conjugate())
    need(all(not x.overlaps(y) for x,y in combinations(roots,2)),"duplicate")
    return len(roots)


def verify():
    for f,pin in [("prediction","91153c51f3bfc12d77b955cffd5ed33e234d754646a9ffa7bfe6a3b1048700b0"),
                  ("ask_space","74709de10949542f3fc1688645e71545a4a98ffbc22a023d25518bef0f735822"),
                  ("ask_extra","86eb6f05fb1d6d9b22464f9a7fbd2f0f3023a99375be6714aab8b0180d5a3c70")]:
        need(sha256(Path(f+".json").read_bytes()).hexdigest()==pin,"seal")
    for k,f in zip(("keys","source"),("keys.json","source.py")):
        need(sha256(Path(f).read_bytes()).hexdigest()==read("commitment")[k],"commitment")
    names="keys opening phase extra space ask_phase ask_extra ask_space prediction".split()
    db={x:read(x) for x in names}
    need(sorted(db["keys"])==sorted(roster()),"roster")
    counts=Counter()
    errors=Counter()
    cases=Counter()
    worst=Counter()
    pairs=[]
    def metric(name,truth,interval):
        counts[name]+=1
        worst[name]=max(worst[name],V.diameter(interval))
        if not V.rect(interval).contains(truth):
            errors[name]+=1
    def compare(truth,v,kind):
        gap=abs(truth-acb(*v)/10**24)
        need(gap<arb("1e-18"),kind)
        worst[kind]=max(worst[kind],float(gap.upper()))
        counts[kind]+=1
    for ix,(key,opening,phase,extra,space,first,choice,forecast,pred) in enumerate(zip(*db.values(),strict=True)):
        k=tuple(key[:3])
        p,d,sign,alt=key[3:]
        n=d//2-int(d%2==0 and sign==-1)
        c=coefficients(p,d,sign,alt)
        a,_,_=V.independent(*k)
        def masked(mask,j):
            u=acb(mask)**(-ordinate(p,j))
            den=1-a[mask]*u+(a[mask]**2-a[mask*mask])*u*u
            factor=1 if mask==p else polynomial(c,acb(p)**(arb(1)/2-ordinate(p,j)))
            return base(k,p,j)*den*factor
        counts["rows"]+=1
        for mask,line in zip(P,opening,strict=True):
            for j,t in enumerate(line):
                compare(masked(mask,j),t,"gas")
        if "reason" in pred:
            errors[pred["reason"]]+=1
            continue
        need({k:v for k,v in pred.items() if k not in ("wave","base_only")}==forecast,"prediction drift")
        need(p==first["p"]==choice["p"]==pred["p"] and first["anchor"]!=p,"prime")
        need((choice["d"],choice["sign"],choice["dim"])==(d,sign,n),"family")
        need(first["ask"]==[3,4],"phase heights")
        missing=max(0,n-rank(p,range(5)))
        points=choice["ask"]
        need(choice["missing"]==missing and len(points)==(missing+1)//2,"budget")
        need(rank(p,list(range(5))+points)>=n,"rank")
        cases[(missing,len(points))]+=1
        counts["critical_only_short"]+=int(len(points)<missing)
        for j,packet in zip(first["ask"]+points,phase+extra,strict=True):
            for mask,t in zip([p,first["anchor"]],packet,strict=True):
                compare(masked(mask,j),t,"gas")
        for target,interval in zip([-a[p],a[p]**2-a[p*p]],pred["local"],strict=True):
            metric("Euler",target,interval)
        for t,interval in zip(c,pred["coeff"],strict=True):
            metric("coordinates",acb(t),[interval,[0,0]])
        s=acb(arb(79)/100,arb(203)/100)
        z=acb(p)**(arb(1)/2-s)
        u=acb(p)**(-s)
        unmasked=base(k,p,-1)*polynomial(c,z)
        deleted=base(k,p,-1)*(1-a[p]*u+(a[p]**2-a[p*p])*u*u)
        need(abs(deleted)>0,"held gas")
        metric("ratio",unmasked/deleted,pred["ratio"])
        for j,v in zip(forecast["ask"],space,strict=True):
            compare(wave(k,p**j,p),v,"spatial inputs")
        truth=sum(t*wave(k,p**j) for j,t in enumerate(c))
        metric("wave",truth,pred["wave"])
        for label in ("ratio","wave"):
            if V.diameter(pred[label])>=1e-6:
                errors[label+" precision"]+=1
        need(V.rect(pred["base_only"]).contains(wave(k,1)),"base control")
        counts["base_pass"]+=int(V.rect(pred["base_only"]).contains(truth))
        if alt:
            i=db["keys"].index(key[:-1]+[0])
            twin=db["prediction"][i]
            same=[h for h in ("opening","phase","ask_phase","ask_extra","space") if db[h][ix]!=db[h][i]]
            if same:
                errors["different "+str(same)]+=1
            gas=max(float(abs(acb(*t)-acb(*v))/10**24) for row,ref in zip(extra,db["extra"][i])
                    for t,v in zip(row,ref))
            dist=abs(V.rect(twin["wave"])-V.rect(pred["wave"]))
            if not dist>0:
                errors["spatial swap"]+=1
            if gas<=2e-18:
                errors["challenge"]+=1
            pairs.append(dict(i=i,j=ix,p=p,d=d,sign=sign,missing=missing,
                              queries=points,max_reply_gap=gas,spatial_separation=float(dist.lower())))
    return dict(counts=dict(counts),errors=dict(errors),worst=dict(worst),
                by_count=[list(t)+[v] for t,v in sorted(cases.items())],pairs=pairs)


if __name__=="__main__":
    out=verify()
    print({k:v for k,v in out.items() if k!="pairs"})
    for key in ("max_reply_gap","spatial_separation"):
        print(key,min(r[key] for r in out["pairs"]))
    save("result",out,"--check" in sys.argv)
