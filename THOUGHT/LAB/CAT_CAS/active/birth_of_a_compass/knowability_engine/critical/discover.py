"""Generic relation discovery. Only one anonymous array enters this program.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from itertools import combinations, combinations_with_replacement
import numpy as np
from ledger import read,save,pin,need

terms=[t for d in range(3) for t in combinations_with_replacement(range(4),d)]


def features(x):
    return np.stack([np.prod(x[...,list(t)],axis=-1) for t in terms],axis=-1)


def search(rows):
    edges={}
    counts=Counter()
    linear=0
    for i,j in combinations(range(rows.shape[1]),2):
        X=features(np.concatenate((rows[:,i],rows[:,j]),axis=1))
        scale=np.linalg.norm(X,axis=0)
        Y=X/np.where(scale==0,1,scale)
        if np.linalg.svd(Y[:,:5],compute_uv=False)[-1]<1e-10:
            linear+=1
        _,s,V=np.linalg.svd(Y,full_matrices=False)
        if s[-1]>1e-10 or s[-2]<1e-9 or np.min(scale)==0:
            continue
        q=V[-1]/scale
        q/=np.max(np.abs(q))
        for m in range(1,4):
            z=np.rint(q*m).astype(int)
            if np.max(abs(q*m-z))>1e-6:
                continue
            if np.linalg.norm(X@z)>1e-10*np.linalg.norm(scale*z):
                continue
            if z[np.flatnonzero(z)[0]]<0:
                z=-z
            key=tuple(map(int,z))
            counts[key]+=1
            edges[i,j]=key
            break
    if not counts:
        return None,[],linear,0
    win=min(counts,key=lambda z:(-counts[z],sum(map(abs,z)),z))
    return win,[list(p) for p,z in edges.items() if z==win],linear,len(counts)


def partition(n,edges):
    adj=[{i} for i in range(n)]
    for i,j in edges:
        adj[i].add(j)
        adj[j].add(i)
    need(all(adj[i]==adj[j] for i,j in edges),"nontransitive")
    return [sorted(g) for i,g in enumerate(adj) if min(g)==i]


def monitor(rows,groups,coeff):
    norms=np.linalg.norm(rows,axis=-1,keepdims=True)
    need(np.min(norms)>0,"zero reading")
    r=rows/norms
    out=[]
    for a,b in combinations(groups,2):
        i,j=map(np.ravel,np.meshgrid(a,b))
        X=features(np.concatenate((r[:,i],r[:,j]),axis=-1))
        out.append(np.median((X@coeff)**2,axis=1))
    return np.array(out)


def forecast(seq,steps):
    # Lowest order affine relation with small residual. Constant fallback
    # to the last value in the absence of a fit is scored separately.
    for k in range(4):
        X=np.stack([np.ones(len(seq)-k)]+[seq[k-l:-l] for l in range(1,k+1)],axis=1)
        coef=np.linalg.lstsq(X,seq[k:],rcond=None)[0]
        err=max(abs(X@coef-seq[k:]))
        if err<1e-10:
            a=list(seq)
            for _ in range(steps):
                a.append(coef[0]+sum(coef[l]*a[-l] for l in range(1,k+1)))
            return dict(order=k,coef=coef.tolist(),fit=float(err),values=a[-steps:])
    return dict(order=None,coef=[],fit=None,values=[seq[-1]]*steps)


def discover(rows,steps):
    rng=np.random.default_rng(190023)
    win,edges,linear,n=search(rows)
    _,bad,_,_=search(np.array([rng.permutation(r,axis=0) for r in rows]))
    need(len(edges)>=3,"no repeated relation")
    groups=partition(rows.shape[1],edges)
    need(len(groups)>1,"no contrasts")
    traj=monitor(rows,groups,win)
    predictions=[forecast(v,steps) for v in traj]
    shuffle=rng.permutation(rows.shape[0])
    wrong=[forecast(v[shuffle],steps) for v in traj]
    ij=list(combinations(range(len(groups)),2))
    schedule=[]
    for h in range(steps):
        scores=[min(p["values"][h] for p,ab in zip(predictions,ij) if a in ab)
                for a in range(len(groups))]
        a=int(np.argmax(scores))
        schedule.append(dict(step=h+1,ref=groups[a][0],score=scores[a]))
    return dict(terms=terms,coeff=win,groups=groups,edges=len(edges),linear=linear,
                different=n,shuffled=len(bad),forecast=predictions,wrong=wrong,
                persistence=traj[:,-1].tolist(),pairs=ij,
                schedule=sorted(schedule,key=lambda p:(-p["score"],p["step"])))


if __name__=="__main__":
    data=discover(np.array(read("training")),16)
    print(data["coeff"],data["edges"],data["linear"],data["shuffled"],list(map(len,data["groups"])))
    print(Counter(p["order"] for p in data["forecast"]),data["schedule"][:2])
    save("rule",dict(data,training=pin("training.json"),program=pin("discover.py")))
