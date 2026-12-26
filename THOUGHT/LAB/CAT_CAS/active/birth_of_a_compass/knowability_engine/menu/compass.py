"""Construct a schedule and precommit all rival paths from the public operator.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from itertools import combinations
from math import isqrt
import numpy as np
from common import read,pin,save,check,S,T,U,E,H,O


def geometry(p):
    group=[[i for i,(d,_) in enumerate(p["columns"]) if d==a] for a in p["groups"]]
    m=len(p["rows"])
    r=len(p["columns"])
    a=np.array(p["rows"],dtype=object).transpose(0,2,1).reshape(2*m,r)
    fields=np.array([[int(i in g) for i in range(r)] for g in group],dtype=object)
    return group,a,fields


def ceiling(n):
    return isqrt(n)+1


def price(p,groups,quantum):
    # For nonreal characters the signed expansion has squared norm h-2.
    caps=[]
    for row in p["rows"]:
        if quantum:
            caps.append(1)
            continue
        sq=max((2*len(g)-1)*sum((abs(row[i][0])+1)**2+(abs(row[i][1])+1)**2
                               for i in g) for g in groups)
        caps.append(min(25,1+isqrt(sq)//S))
    return caps


def exact_cost(f,w,b,mat,groups,caps,mult):
    r=[b*S-int(target)*S*T for target in f]
    for a,row in zip(w,mat):
        r=[v+a*int(x) for v,x in zip(r,row)]
    model=max(sum(mult*abs(r[i]) for i in g) if mult==2 else max(abs(r[i]) for i in g)
              for g in groups)
    bank=sum(abs(v) for v in w)*(mult*max(map(len,groups)) if mult==2 else 1)
    sensor=sum(ceiling(u*u+v*v)*(cap*(S//E)+S//U)
               for u,v,cap in zip(w[::2],w[1::2],caps))
    return model+bank+sensor+S*T//O


def ceiling15(n):
    return -(-n*10**15//(S*T))


def fit(ids,groups,a,f,cap,mult):
    mat=a[[j for i in ids for j in (2*i,2*i+1)]]
    x=np.array(mat,float)/float(S)
    y=np.array(f,float)
    coeff=np.linalg.lstsq((x-x.mean(axis=1,keepdims=True)).T,
                           (y-y.mean(axis=1,keepdims=True)).T,rcond=None)[0].T
    out=[]
    limits=[]
    for target,values in zip(f,coeff):
        w=[round(float(t)*T) for t in values]
        b=round((T*S*sum(target)-sum(t*int(sum(row)) for t,row in zip(w,mat))) /
                (S*len(target)))
        cost=exact_cost(target,w,b,mat,groups,[cap[i] for i in ids],mult)
        out.append([b]+w)
        limits.append(cost)
    return max(limits),dict(sites=list(ids),forms=out,limits_e15=list(map(ceiling15,limits)))


def centered(a):
    # Centroid in U-units. Integer half-up.
    return [(2*int(sum(row))*U+len(row)*S)//(2*len(row)*S) for row in a]


def rival(ix,a,f,center):
    # w +/- v/(rH) about the uniform positive packet mixture.
    mat=np.vstack([np.ones(a.shape[1]),np.asarray(a[ix],float)/float(S)])
    _,s,v=np.linalg.svd(mat,full_matrices=True)
    null=v[len(s):]
    proj=(np.array(f,float)@null.T)@null
    r=a.shape[1]
    options=[]
    for x in proj:
        if np.max(np.abs(x))<1e-15:
            continue
        z=[round((H-r)*float(t)/np.max(np.abs(x))) for t in x]
        z[-1]=-sum(z[:-1])
        if max(map(abs,z))>H:
            continue
        gap=max(abs(sum(i*t for i,t in zip(row,z))) for row in f)
        options.append((gap,z))
    check(options,"missing centroid direction")
    gap,z=max(options)
    # Displacement of each true reply from the common quantized transcript.
    dx=[abs(sum(t*int(s) for t,s in zip(z,a[j])))+
        H*abs(int(sum(a[j]))-r*(S//U)*center[j])+r*H for j in ix]
    bound=max(dx)
    return dict(z=z,gap_floor_ppb=2*int(gap)*10**9//(r*H),
                inside=bool(2*bound*E<r*H*S),wide=bool(8192*int(gap)>=r*H))


def choose(tag,p):
    groups,a,f=geometry(p)
    caps=price(p,groups,tag=="walk")
    m=len(p["rows"])
    k=m-2
    indices=list(range(m))
    mult=1 if tag=="walk" else 2
    def solve(ids):
        return fit(ids,groups,a,f,caps,mult)
    plans=[solve(list(ids)) for ids in combinations(indices,k)]
    best,plan=min(plans,key=lambda x:(x[0],x[1]["sites"]))
    regular=[(2*j*(m-1)+k-1)//(2*(k-1)) for j in range(k)]
    controls={name:solve(ids)[1] for name,ids in
              [("prefix",indices[:k]),("even",regular),("full",indices)]}
    center=centered(a)
    paths=[]
    for ids in combinations(indices,k-1):
        row=rival([j for i in ids for j in (2*i,2*i+1)],a,f,center)
        paths.append(dict(drop=[i for i in indices if i not in ids],**row))
    real=rival(list(range(0,2*m,2)),a,f,center)
    return (dict(caps=caps,plan=plan,controls=controls,
                 all_costs_e15=[ceiling15(t) for t,_ in plans],
                 passed=sum(t*8192<S*T for t,_ in plans),
                 ppm=sum(t*10**6<S*T for t,_ in plans)),
            dict(centroid=center,paths=paths,real=real))


if __name__=="__main__":
    bank=read("bank16")
    check(pin("bank16")==read("independent")["bank"],"calibration not checked")
    rules,rivals={},{}
    for tag,p in bank.items():
        t,v=choose(tag,p)
        rules[tag],rivals[tag]=t,v
        print(tag,"mask",t["plan"]["sites"],"limits",t["plan"]["limits_e15"],
              "pass",t["passed"],t["ppm"],"paths",len(v["paths"]),
              sum(u["inside"] and u["wide"] for u in v["paths"]),
              "real",v["real"]["wide"],v["real"]["inside"])
    save("rivals",dict(panels=rivals,bank=pin("bank16")))
    save("filters",dict(panels=rules,bank=pin("bank16"),rivals=pin("rivals")))
