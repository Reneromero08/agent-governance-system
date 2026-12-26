"""Project with the sealed law. Search for convex separators and explicit rivals.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: public table, frozen rule, two support sets and old sites.
VERIFICATION INPUTS: E18 interior weights and perturbation bound only for witness().
"""
from ledger import need,read,pin,save,HERE,S,E
from fractions import Fraction as F
import numpy as np
import sys
sys.path.insert(0,str(HERE.parent/"fields"))
from geometry import supports,split,H,lp

P=1<<54


def rowpair(site,ref=None,real=False):
    x,y=map(list,zip(*site))
    peak=max([S]+[abs(a)+abs(b)+2 for a,b in site])
    e=1+(peak+E-1)//E
    if ref is None:
        return [(x,e)] if real else [(x,e),(y,e)]
    a,b=site[ref]
    k=max(abs(a),abs(b))
    need(k>0,"empty reference")
    # The calibrated scalar is (a*d-b*c)/k, with a,b held fixed.
    v=[round(F(a*d-b*c,k)) for c,d in site]
    return [(v,(e*(abs(a)+abs(b))+k-1)//k+1)]


def games():
    r=read("rule")
    t=read("observed")
    c=t["critical"]
    gas=t["ordinary"]
    need(r["coeff"]==[0]*8+[1,0,-1]+[0]*4,"sealed relation")
    old=read("../fields/waves")["rows"]
    prefix=sum((rowpair(list(zip(x,y))) for x,y in zip(old[::2],old[1::2])),[])
    plan=[(s["step"]-1,t["key"][s["ref"]]) for s in r["schedule"]]
    rank=[j for j,_ in plan]
    for j in range(3,16,4):
        u=(25+j)//4
        need(gas[j]==[list(p) for p in zip(*old[2*u-2:2*u])],"old gas")
    return prefix,dict(
        relation=[(25+j,rowpair(c[j],ref)) for j,ref in plan],
        real=[(25+j,rowpair(c[j],real=True)) for j in rank],
        complex=[(25+j,rowpair(c[j])) for j in rank],
        first=[(25+j,rowpair(v)) for j,v in enumerate(c)],
        gas=[(25+j,rowpair(v)) for j,v in enumerate(gas) if (25+j)%4],
        gas_ranked=[(25+j,rowpair(gas[j])) for j in rank if (25+j)%4])


def check(data,a,b):
    X=np.array([r for r,_ in data],float)/S
    unit=np.array([e for _,e in data],float)*E/S
    A=X[:,a].T/unit
    B=X[:,b].T/unit
    # Maximize a common margin about a free threshold with unit l1 budget.
    m=len(data)
    M=np.vstack((-A,B))
    signs=np.r_[np.ones(len(a)),-np.ones(len(b))]
    G=np.column_stack([M,-M,signs,np.ones(len(signs))])
    obj=np.r_[np.zeros(2*m+1),-1.]
    res=lp(obj,A_ub=np.vstack([G,np.r_[np.ones(2*m),0,0]]),
           b_ub=np.r_[np.zeros(len(signs)),1.],bounds=[(0,None)]*(2*m)+[(None,None)]*2)
    if res.success:
        w=[round(u*P) for u in (res.x[:m]-res.x[m:2*m])/unit]
        v=[sum(q*r[i] for q,(r,_) in zip(w,data)) for i in a+b]
        lo=min(v[:len(a)])
        hi=max(v[len(a):])
        e=sum(abs(q)*cost for q,(_,cost) in zip(w,data))
        if lo-hi>2*e:
            return dict(status="separated",w=w,lo=lo,hi=hi,tax=e,
                        margin=(lo-hi-2*e)/(S*P),safety=(lo-hi)/(2*e),calls=1)
    # Seek a primal common reply, maximizing the minimum mixture weight.
    n=len(a)+len(b)
    table=np.column_stack((X[:,a],-X[:,b],np.zeros(m)))
    cons=np.vstack((table,np.r_[np.ones(len(a)),np.zeros(len(b)+1)],
                    np.r_[np.zeros(len(a)),np.ones(len(b)),0.]))
    fit=lp(np.r_[np.zeros(n),-1.],A_eq=cons,b_eq=np.r_[np.zeros(m),1.,1.],
           A_ub=np.column_stack((-np.eye(n),np.ones(n))),b_ub=np.zeros(n))
    if fit.success:
        x=split(fit.x[:len(a)])
        y=split(fit.x[len(a):-1])
        vec=x+[-j for j in y]
        off=max(abs(sum(r[i]*z for i,z in zip(a+b,vec))) for r,_ in data)
        if E*(off+6*H)<S*H:
            return dict(status="rival",x=x,y=y,off=off,calls=2)
    return dict(status="unknown",dual=res.status,primal=fit.status,calls=2)


def witness(row,a,b):
    data=read("../fields/obstruction")["result"]
    correction=F(read("../fields/exact")["proof"]["correction"])
    r,e=row
    d=abs(sum(q*(x-y) for q,x,y in zip(r,data["x"],data["y"])))
    loss=correction*sum(abs(r[i]) for i in a+b)
    safe=(F(d,H)-loss-2*e)/S
    return dict(offset=d,loss=str(loss),guaranteed=str(safe),gap=float(safe))


def run():
    pair=read("../fields/obstruction")["result"]["pair"]
    a,b=[supports[u] for u in pair]
    need(not set(a)&set(b),"supports")
    old,sets=games()
    base=check(old,a,b)
    print("old",base["status"],flush=True)
    paths={}
    for key,sites in sets.items():
        rows=old.copy()
        seq=[]
        for t,new in sites:
            rows.extend(new)
            cert=check(rows,a,b)
            seq.append(dict(t=t,**cert))
            if cert["status"]=="separated":
                break
        paths[key]=seq
        print(key,[v["status"] for v in seq],seq[-1].get("safety"),flush=True)
    focus=witness(sets["relation"][0][1][0],a,b)
    print("witness gap",focus["gap"])
    save("certificates",dict(old=base,paths=paths,pair=pair,focus=focus,
         calls=base["calls"]+sum(v["calls"] for seq in paths.values() for v in seq),
         sources={k+".json":pin(k+".json") for k in
                  ("../fields/obstruction","../fields/exact","../fields/waves","observed","rule")}))


if __name__=="__main__":
    run()
