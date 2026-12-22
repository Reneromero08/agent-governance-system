"""Recover harmonics from increments. Never unwrap across a missing point.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant
"""
from units import *
import numpy as np
from functools import lru_cache
def bases():
    return [b for b in range(2,32) if not any(a**j==b for a in range(2,6)
                                              for j in range(2,6))]
def budget(b,j):
    return 4/(j*arb(b**j).sqrt())
def design():
    columns=[(1,0)]
    bound=[arb(7)]
    rest=[]
    for b in bases():
        j=1
        while arb(b**j).log()<21:
            columns.append((b,j))
            bound.append(budget(b,j))
            j+=1
        rest.append((budget(b,j)/(1-1/arb(b).sqrt())).upper())
    tail=sum(sorted(rest,reverse=True)[:4])
    targets=[0]+[i for i,(b,j) in enumerate(columns) if j in (1,2)]
    t=[arb(i)/32 for i in ticks]
    a=[[-x]+[(x*f).sin() for f in []] for x in t]
    for b,j in columns[1:]:
        f=arb(b**j).log()
        for k,x in enumerate(t):
            a[k].append((x*f).sin())
    return columns,bound,targets,tail,arb_mat(a),np.array(a,dtype=float)
def increments(row):
    inds=[]
    values=[]
    for j,(u,v) in enumerate(zip(row,row[1:])):
        if u is None or v is None:
            continue
        dt=arb(ticks[j+1]-ticks[j])/32
        d=arb(v-u)/10000
        options=[d+2*k*pi for k in range(-2,3)
                 if not (d+2*k*pi < -17*dt-arb(".0004") or d+2*k*pi > 27*dt+arb(".0004"))]
        need(len(options)==1,"turn")
        inds.append(j)
        values.append(options[0])
    return inds,values
def project(info,row):
    columns,bound,targets,tail,A,F=info
    inds,values=increments(row)
    scales=np.array(bound,dtype=float)
    # Use increments internally. Restore the induced noise on the original angles.
    B=np.diff(F,axis=0)[inds]*scales
    G=B.T@B+0.002**2*np.eye(len(scales))
    P=scales[targets,None]*np.linalg.solve(G,B.T)[targets]
    U=np.zeros((len(targets),len(ticks)))
    U[:,inds]-=P
    U[:,np.array(inds)+1]+=P
    # Rebuild every multiplier exactly (binary doubles are just proposed weights).
    W=arb_mat(U.tolist())
    E=W*A
    V=arb_mat(P.tolist())*arb_mat([[v] for v in values])
    # Floating differencing above need not equal its exact counterpart. Pay for it.
    ans={}
    costs=[]
    for i,h in enumerate(targets):
        w=arb(0)
        rnd=arb(0)
        k=0
        prev=arb(0)
        for j in range(len(ticks)):
            nxt=arb(0)
            if k<len(inds) and inds[k]==j:
                nxt=arb(float(P[i,k]))
                k+=1
            w+=abs(W[i,j])
            rnd+=abs(prev-nxt-W[i,j])
            prev=nxt
        noise=(w+2*rnd)*(arb(".0002")+tail)+rnd*10000
        err=[abs(E[i,k]-int(k==h))*u for k,u in enumerate(bound)]
        rem=err[0]+sum(sorted([sum(e for e,(d,j) in zip(err,columns) if d==b).upper()
                              for b in bases()],reverse=True)[:4])
        rad=(rem+noise).upper()
        costs.append([*columns[h],up(rem),up(noise)])
        ans[columns[h]]=V[i,0]+arb(0,rad)
    return ans,costs,len(inds)
def integers(x,allowed):
    return [a for a in allowed if x.contains(a)]
def infer(info,row):
    c,costs,length=project(info,row)
    conductor=integers(c[1,0].exp(),range(1,1025))
    need(conductor,"conductor contradiction")
    out=[]
    for b in bases():
        x=c[b,1]*arb(b).sqrt()/2
        y=(x*x-b*c[b,2])/2
        allowed=integers(y,[-1,0,1])
        if not x.contains(0):
            allowed=[v for v in allowed if v]
        tr=integers(x,range(-2,3))
        need(allowed and tr,"incompatible")
        out.append(dict(b=b,trace=box(x),det=box(y),d=allowed,a=tr,first_only=not x.contains(0)))
    return dict(level=conductor,slots=length,bases=out,costs=costs,slope=box(c[1,0]))
if __name__=="__main__":
    info=design()
    protect(["angles"],"harmonics")
    rows=[]
    for i,t in enumerate(get("angles")):
        r=infer(info,t)
        rows.append(r)
        print(i,r["slots"],len(r["level"]),sum(len(x["d"])>1 for x in r["bases"]),flush=True)
    record("harmonics",rows)
