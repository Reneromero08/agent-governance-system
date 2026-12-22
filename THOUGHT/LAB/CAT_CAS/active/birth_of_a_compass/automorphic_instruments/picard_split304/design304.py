"""Enumerate complete angular responses, then search by separation alone.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify304.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover measurements that break square-free branch ambiguity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new repeated-prime shells on the 18 Study 302 locations
OFF-FRAME: finite Hecke mixture identifiability and numerical Picard transfer
"""
from itertools import combinations,product
from math import prod
from pathlib import Path
import json
import numpy as np

P=(5,13,17,29)
THETA=np.angle([2+1j,3+2j,4+1j,5+2j])
H=["base"]+[f"{axis}{p}" for p in P for axis in ("M","D")]
EPS=1e-4


def prior():
    calls=json.loads(Path("../picard_gas302/pred302.json").read_bytes())["calls"]
    data=[]
    for idx,row in enumerate(calls):
        if row["m"]!=4:
            continue
        singles=np.array(row["singles"])
        mu=singles/(2*np.cos(4*THETA))
        v=2*np.sin(4*THETA)
        cov={(i,j):(singles[i]*singles[j]-value)/(v[i]*v[j])
             for (i,j),value in zip(combinations(range(4),2),row["pairs"],strict=True)
             if (i,j)!=(2,3)}
        anchor=np.sqrt(cov[0,1]*cov[0,2]/cov[1,2])
        d=np.array([anchor]+[cov[0,j]/anchor for j in (1,2,3)])
        data.append(dict(packet=idx,mu=mu.tolist(),d=d.tolist(),
                         check=float(abs(d[1]*d[3]-cov[1,3]))))
    if len(data)!=18:
        raise ValueError("population")
    return data


def menu():
    return sorted((prod(p**e for p,e in zip(P,w,strict=True)),m,w)
        for w in product(range(5),repeat=4) if 0<sum(w)<=4
        and prod(p**e for p,e in zip(P,w,strict=True))<=221**2
        for m in range(0,25,4))


def predict(data,words,delta):
    # Axes: anonymous record, alternative, joint sign, prime.
    R,S=np.array(list(product((-1,1),repeat=2))).T
    mask=np.vstack((np.zeros(8),np.eye(8))).reshape(1,9,1,4,2)
    mu=np.array([d["mu"] for d in data])[:,None,None,:]
    gap=np.array([d["d"] for d in data])[:,None,None,:]
    M=mu+delta*mask[...,0]*S.reshape(1,1,4,1)
    D=gap*R.reshape(1,1,4,1)+delta*mask[...,1]*S.reshape(1,1,4,1)
    def tower(t):
        a=[np.ones_like(t),t]
        for _ in range(3):
            a.append(t*a[-1]-a[-2])
        return a
    x,y=tower(M+D),tower(M-D)
    cache={}
    def local(i,m,e):
        if (i,m,e) not in cache:
            u=np.exp(-1j*m*THETA[i])
            cache[i,m,e]=sum(x[j][...,i]*y[e-j][...,i]*u**(2*j-e) for j in range(e+1))
        return cache[i,m,e]
    table=np.array([prod(local(i,m,e) for i,e in enumerate(w) if e).mean(axis=-1)
                    for _,m,w in words])
    if np.max(abs(table.imag))>1e-10 or not np.isfinite(table).all():
        raise ValueError("reflection")
    return table.real


def run():
    data=prior()
    words=menu()
    tab=predict(data,words,1/8)
    off=predict(data,words,0.)
    a,b=np.triu_indices(len(H),1)
    gaps=abs(tab[:,:,a]-tab[:,:,b]).reshape(len(words),-1)
    sq=[i for i,(_,_,w) in enumerate(words) if max(w)<=1]
    single=np.min(gaps,axis=1)
    pair=[]
    for i in range(len(words)-1):
        z=np.maximum(gaps[i],gaps[i+1:]).min(axis=1)
        pair.append(z)
    margin=max(float(z.max()) for z in pair)
    i=next(i for i,z in enumerate(pair) if z.max()==margin)
    best=[i,i+1+int(pair[i].argmax())]
    if single.max()>2*EPS:
        best=[int(single.argmax())]
        margin=float(single.max())
    direct=[i for i,(n,m,w) in enumerate(words) if n in [p*p for p in P] and m==0]
    select=best+direct
    records=[dict(norm=words[i][0],m=words[i][1],powers=words[i][2],table=tab[i].tolist(),
                  alone=float(single[i])) for i in select]
    search=dict(menu=len(words),pairs=sum(map(len,pair)),passing=sum(int(np.sum(z>2*EPS)) for z in pair),
                strongestSingle=float(single.max()),best=margin,off=float(np.ptp(off,axis=2).max()),
                squarefree=len(sq),squareDelta=float(gaps[sq].max()),
                direct=float(np.min(gaps[direct].max(axis=0))))
    print(search,[(r["norm"],r["m"]) for r in records],flush=True)
    return dict(request=sorted(set(v["norm"] for v in records)),prior=data,search=search,
                labels=H,chosen=len(best),readings=records)
