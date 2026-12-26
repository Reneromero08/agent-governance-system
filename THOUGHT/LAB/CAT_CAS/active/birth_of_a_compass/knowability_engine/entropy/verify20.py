"""Independent proof audit without a linear programming solver.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import numpy as np
from fractions import Fraction as F
from itertools import combinations
from collections import Counter
from receipts import read,save,need,pin,HERE,E,S

H=1<<51


def rank(M):
    r,c=M.shape
    scale=1<<43
    # Independent least-squares candidate. Bound the true right-inverse
    # defect even if each real entry moves by a full center unit.
    R=np.linalg.lstsq(M.astype(float)/S,np.eye(r),rcond=None)[0]
    B=np.array([[int(round(v*scale)) for v in row] for row in R],object)
    err=M@B-np.eye(r,dtype=object)*scale*S
    z=F(max(abs(err).sum(axis=1))+c*max(abs(B).sum(axis=1)),scale*S)
    need(z<1,"affine rank")
    return float(z)


def groupcheck(p,rows,g):
    a=read("learn_key")["info"][p]
    b=read("menu_key")["info"][p]
    for key in ("fields","order","sizes"):
        need(a[key]==b[key],"binding")
    labels=np.repeat(a["fields"],a["sizes"])[a["order"]]
    pairs={tuple(t) for group in g["parts"] for t in combinations(group,2)}
    true={(i,j) for i,j in combinations(range(len(labels)),2) if labels[i]==labels[j]}
    found=set()
    # Check each field direction on every fresh plane. The tolerance is
    # derived solely from the unit coordinate enclosure. Exclude generic
    # near alignment by requiring all sites to agree.
    for i,j in combinations(range(len(labels)),2):
        for site in rows:
            u,v=site[i]
            x,y=site[j]
            if abs(u*y-v*x)>abs(u)+abs(v)+abs(x)+abs(y)+2:
                break
        else:
            found.add((i,j))
    need(found==pairs==true and g["pairs"]==len(true),"group transfer")
    return [int(labels[group[0]]) for group in g["parts"]]


def view(planes,name,a,b,axes):
    # Original precise projection numerator, denominator, amplification
    # numerator, and coordinate radius. No calls to the design code.
    result=[]
    for t,site in enumerate(planes):
        x,y=map(list,zip(*site))
        cost=2+(max(S,max(abs(i)+abs(j)+2 for i,j in site))-1)//E
        if name=="raw":
            result.extend([(x,1,1,cost),(y,1,1,cost)])
            continue
        if name=="centroid":
            u,v=[sum(col[i] for i in a)*len(b)-sum(col[i] for i in b)*len(a) for col in (x,y)]
            div=max(abs(u),abs(v))
            u,v=(round(F(u<<40,div)),round(F(v<<40,div))) if div else (1,0)
        elif name=="turn":
            v,t0=axes[t]
            u=-t0
        elif name=="learned":
            u,v=axes[t]
        else:
            u,v=dict(real=(1,0),imag=(0,1))[name]
        m=max(abs(u),abs(v))
        need(m>0,"zero axis")
        result.append(([u*i+v*j for i,j in site],m,abs(u)+abs(v),cost))
    return result


def tie_at(tie,rows,a,b):
    x,y=tie["x"],tie["y"]
    need(len(a)==len(x) and len(b)==len(y) and sum(x)==sum(y)==H
         and min(x+y)>=0 and tie["status"]=="rival","tie weight")
    signed=x+[-t for t in y]
    ix=a+b
    worst=F(0)
    for r,k,n,_ in rows:
        raw=abs(sum(r[j]*v for j,v in zip(ix,signed)))
        worst=max(worst,F((raw+2*n*H)*E,S*k*H))
    # Coordinate differences < 1/E ensure midpoint lies in each disk.
    need(worst<1,"unverified common reply")
    return float(worst)


def gap(weights,rows,a,b):
    # Bound the exact score directly, before rounding projected centers.
    val=[F(0)]*len(rows[0][0])
    e=F(0)
    for w,(r,k,n,cost) in zip(weights,rows,strict=True):
        e+=abs(w)*F(cost*n+k,k)
        val=[v+F(w*u,k) for v,u in zip(val,r,strict=True)]
    l=min(val[i] for i in a)
    h=max(val[i] for i in b)
    need(l-h>2*e,"weak separator")
    return l,h,e


def audit_task(t,sites,parts):
    a=sorted(i for j in t["cut"] for i in parts[j])
    b=sorted(set(range(len(sites[0])))-set(a))
    need([len(a),len(b)]==t["sizes"],"binding")
    program=t["program"]
    axes=program["axes"]
    k=len(axes)
    lower={}
    prices={}
    calls=0
    for name,v in t["costs"].items():
        calls+=sum(item[2] for item in v["trail"])
        low,high=v["low"],v["high"]
        need((high==low+1) if high else (low==len(sites)),"indecisive bisection")
        m=2 if name=="raw" else 1
        r=view(sites[:high],name,a,b,axes)
        lower[name]=tie_at(v["tie"],r[:low*m],a,b)
        if high:
            gap(v["separator"]["w"],r,a,b)
        prices[name]=high
    need(prices["raw"]==k and program["pass_bound"],"budget")
    raw=t["costs"]["raw"]["separator"]["w"]
    need(raw==sum(axes,[]),"dual blocks")
    lower["turn"]=tie_at(t["rotated"],view(sites[:k],"turn",a,b,axes),a,b)
    calls+=t["rotated"]["calls"]
    L,U,e=gap([max(abs(x),abs(y)) for x,y in axes],
              view(sites[:k],"learned",a,b,axes),a,b)
    threshold=F(program["threshold2"],2)
    safe=min(L-threshold,threshold-U)/e
    need(safe>1,"threshold")
    n=len(a)+len(b)
    M=np.zeros((2+2*k,n),object)
    M[0,:len(a)]=S
    M[1,len(a):]=S
    M[2:]=np.array(sites[:k],object).transpose(0,2,1).reshape(2*k,n)[:,a+b]
    M[2:,len(a):]*=-1
    signed=rank(M)
    return dict(prices=prices,cut=t["cut"],vertices=len(a)*len(b),dimension=n-2,
                signed=n-len(M),signed_defect=signed,lower=lower,calls=calls,
                factor=float(safe),sides=[a,b])


def check_packets(panels,design,rows):
    dec=read("decisions")
    need(dec["seal"]==pin("instruments.json") and dec["input_digest"]==pin("packets.json"),"seal")
    data=read("packets")
    truth=read("answers")
    count=Counter()
    spent=hits=0
    seen=set()
    for (p,j,msg),(side,kind,recipe),output in zip(data,truth,dec["calls"],strict=True):
        task=design[p]["tasks"][j]
        prog=task["program"]
        legal=panels[p]["tasks"][j]["sides"][side]
        ids,weights=map(list,zip(*recipe))
        need(set(ids)<=set(legal) and min(weights)>=0 and sum(weights)>0,"invalid")
        marker=(p,j,side,kind,ids[0] if kind=="column" else None)
        need(marker not in seen,"repeat")
        seen.add(marker)
        if kind=="column":
            need(len(ids)==1,"nonvertex")
        elif kind=="rival":
            expected=task["costs"]["raw"]["tie"]["xy"[side]]
            need(weights==expected and ids==legal,"tie")
        else:
            need(ids==legal and min(weights)>0,"incomplete")
        den=sum(weights)
        total=0
        for t,((u,v),r) in enumerate(zip(prog["axes"],msg,strict=True)):
            site=rows[p][t]
            k=max(abs(u),abs(v))
            X,Y=[sum(site[i][l]*w for i,w in recipe) for l in (0,1)]
            delta=S//E*13//20
            need(2*(delta+1)**2*E**2<S**2,"disk")
            target=u*X+v*Y+den*(2*side-1)*delta*(abs(u)+abs(v))
            need(2*abs(k*den*r-target)<=k*den,"message")
            total+=k*r
        need(output==int(2*total<prog["threshold2"]),"decoder")
        spent+=len(msg)
        count[kind]+=1
        hits+=int(side==output)
    return dict(packets=len(data),hits=hits,counts=dict(count),measurements=spent)


def run():
    rows=read("menu")
    design=read("instruments")
    need(design["menu"]==pin("menu.json") and design["groups"]==pin("groups.json"),"bindings")
    panels=[]
    for p,panel in enumerate(design["panels"]):
        block=rows[p]
        g=read("groups")["groups"][p]
        labels=groupcheck(p,block,g)
        n=len(block[0])
        data=np.array(block,object).transpose(1,0,2).reshape(n,-1)
        bound=rank(np.column_stack(([S]*n,data)))
        tasks=panel["tasks"]
        need([t["cut"] for t in tasks]==[[0,i,j] for i,j in combinations(range(1,6),2)],"not exhaustive")
        results=[audit_task(t,block,g["parts"]) for t in tasks]
        print("panel",p,"rank",n,"labels",labels,"worst",min(t["factor"] for t in results),flush=True)
        panels.append(dict(labels=labels,rank=n,rank_defect=bound,tasks=results))
    score=check_packets(panels,design["panels"],rows)
    print(score)
    save("audit",dict(panels=panels,score=score,decisions=pin("decisions.json")))


if __name__=="__main__":
    run()
