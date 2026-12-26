"""Check the faces against exact prime powers and invariance to all other deletions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from faces import *
from collections import Counter


def local(p,z,a,e):
    u=(-z*R(p).log()).exp()
    w=1/(p*u)
    return (1-a*u+e*u*u)/(1-a*w+e*w*w)


def reference(p,axis,mask):
    # eta(z) eta(23z) equals q times the ordinary Euler product below 23.
    a=[1]+[0]*p
    for i in range(1,len(a)):
        for j in range(len(a)-1,i-1,-1):
            a[j]-=a[j-i]
    chi=1 if any((i*i+23)%p==0 for i in range(p)) else -1
    if p==2:
        chi=1 if -23%8==1 else -1
    w=[local(p,C(axis,t),a[p-1],chi) for t in places()]
    return [product(w[j::17],mask) for j in range(17)]


def inspect():
    need(Path("assignment.sha256").exists(),"unsealed")
    keys,out=load("masks"),load("decisions")
    panel=load("cube")
    need(len(keys)==len(out)==len(panel)==21,"size")
    stats={}
    for label in out[0]:
        rows=[w[label] for w in out]
        target=[m if m%13 else -1 for m in keys]
        score={col:sum(w[col]==x for w,x in zip(rows,target)) for col in ["decision","first","edge"]}
        score["inside"]=sum(w["decision"]==x for w,x in zip(rows,target) if x!=-1)
        score["outside"]=sum(w["decision"]==-1 for w,x in zip(rows,target) if x==-1)
        if label=="center_modulus":
            need(all(w["decision"]==1 for w in rows),"boundary")
        else:
            need(score["decision"]==21,"diagnostic")
        stats[label]=score
    for tag,axis,site in [("outer",0,"1.75"),("center",2,".5")]:
        witnesses={d:signals(row,axis) for d,row in zip(keys,panel)}
        stats[tag]["full_min"]=min(float(abs(v[0][0]-1).lower()) for d,v in witnesses.items() if d%13==0)
        other=reference(13,site,15)
        for d,v in witnesses.items():
            if d%13==0:
                need(all(z[0].overlaps(t) for z,t in zip(v,other)),"outside polynomial")
            else:
                need(all(z[0].contains(1) for z in v),"global face")
        cells=[]
        for i,p in enumerate(PRIMES):
            truth=reference(p,site,15^(1<<i))
            on=[]
            off=[]
            for d,v in witnesses.items():
                if d%13==0:
                    continue
                for j,y in enumerate(v):
                    z=y[i+1]
                    if d%p==0:
                        need(z.overlaps(truth[j]),"prime defect")
                        on.append(float(abs(z-1).lower()))
                    else:
                        need(z.contains(1),"innocent")
                        off.append(float(abs(z-1).upper()))
            cells.append(dict(p=p,present=min(on),null=max(off),real=envelope(truth[0])))
        stats[tag]["cells"]=cells
    return stats


if __name__=="__main__":
    out=inspect()
    for name,r in out.items():
        print(name,{k:v for k,v in r.items() if k!="cells"})
        print([(x["p"],x["present"],x["null"]) for x in r.get("cells",[])])
    save("validation",out)
