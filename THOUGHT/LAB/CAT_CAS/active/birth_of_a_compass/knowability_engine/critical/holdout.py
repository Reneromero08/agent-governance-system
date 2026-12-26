"""Fresh critical-line and matched ordinary calibrations. No new fitting.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from ledger import need,read,save,pin,S
from source import build,fields,order,get,ordinary,R,C,P,grid,box
import numpy as np
from discover import search,monitor
from itertools import combinations

FROZEN="d5de2ac8eaeb76a9e3cd2e709ca60ea19be4344ad0e0629d2d3e71c6a2646fbd"


def split(d,t):
    s=C(R(1)/2,t)
    scale=R(d).sqrt()/(2*P)
    N=int(((110+P*t/2)*scale).ceil().unique_fmpz())
    q=(-1/scale).exp()
    mul=1/(C(scale)**s*s.gamma())
    tail=4*scale*q**(N+1)/(1-q)*abs(mul)
    need(tail<R(2)**-94,"theta remainder")
    rows=[box(f,N) for f in grid(d)]
    entries={}
    for n in sorted(set().union(*rows)):
        x=C(n/scale)
        entries[n]=x**(-s)*x.gamma_upper(s)+x**(s-1)*x.gamma_upper(1-s)
    z=[sum(entries[n]*a for n,a in counts.items()) for counts in rows]
    return [(z[0]-p)*mul for p in z[1:]],tail,len(entries)


def release():
    need(pin("rule.json")==FROZEN and read("rule")["program"]==pin("discover.py"),"unsealed")
    mats=build()
    rows=[]
    control=[]
    gamma=checked=bessel=baseline=0
    for t in range(25,41):
        v,k=get(mats,t)
        bessel+=k
        w,k=get(mats,t,ordinary)
        baseline+=k
        rows.append(v)
        control.append(w)
        col=0
        for d,W in zip(fields,mats,strict=True):
            h,tail,k=split(d,t)
            gamma+=k
            for u in W:
                z=sum(a*b for a,b in zip(u,h,strict=True))
                x,y=v[col]
                need(max(abs(z.real*S-x),abs(z.imag*S-y))+tail*S*sum(map(abs,u))<1,"split")
                col+=1
                checked+=1
        need(col==len(v),"all modes")
        if t%4==0:
            print(t,checked,gamma,flush=True)
    save("observed",dict(critical=rows,ordinary=control,key=order(),rule=FROZEN,
                         bessel=bessel,ordinary_bessel=baseline,gamma=gamma,checked=checked))


def compare():
    r=read("rule")
    h=read("observed")
    g=r["groups"]
    q=r["coeff"]
    x=np.array(h["critical"],float)[:,h["key"]]/S
    y=np.array(h["ordinary"],float)[:,h["key"]]/S
    tags=np.repeat(fields,read("../fields/waves")["sizes"])[h["key"]]
    true={(i,j) for i,j in combinations(range(len(tags)),2) if tags[i]==tags[j]}
    def evaluate(z):
        win,edges,_,_=search(z)
        found=set(map(tuple,edges))
        return dict(correct=len(found&true),missed=len(true-found),extra=len(found-true),
                    match=bool(win and list(win)==q))
    train=evaluate(np.array(read("training")))
    actual=monitor(x,g,q)
    pred=np.array([v["values"] for v in r["forecast"]])
    wrong=np.array([v["values"] for v in r["wrong"]])
    persistence=np.array(r["persistence"])[:,None]
    scales=np.random.default_rng(19).choice([-5.,-2.,0.25,3.],size=x.shape[:2])
    rescaled=monitor(x*scales[:,:,None],g,q)
    mapped=[int(tags[a[0]]) for a in g]
    log_ratios=np.array([abs(np.log(mapped[i]/mapped[j])) for i,j in r["pairs"]])
    law=np.sin(np.outer(log_ratios,np.arange(25,41))/2)**2
    rec=[v["coef"] for v in r["forecast"]]
    d=[np.arccos(np.clip(v[1]/2,-1,1)) if len(v)==3 else 0 for v in rec]
    def err(a):
        return dict(max=float(abs(a-actual).max()),mean=float(abs(a-actual).mean()))
    # Additional check on every individual pair, avoiding any median masking.
    full=[]
    for i,j in r["pairs"]:
        full.extend((a,b) for a in g[i] for b in g[j])
    ii,jj=np.array(full).T
    u=x/np.linalg.norm(x,axis=2,keepdims=True)
    point=(u[:,ii,0]*u[:,jj,1]-u[:,ii,1]*u[:,jj,0])**2
    all_pred=np.repeat(pred,[len(g[i])*len(g[j]) for i,j in r["pairs"]],axis=0)
    maximum=float(abs(point.T-all_pred).max())
    need(r["terms"][8]==[0,3] and r["terms"][10]==[1,2] and
         [i for i,k in enumerate(q) if k]==[8,10] and q[8]==-q[10]==1,"reader hypothesis")
    ordinary_error=err(monitor(y,g,q))
    report=dict(train=train,test=evaluate(x),ordinary=evaluate(y),prediction=err(pred),
                persistence=err(persistence),wrong=err(wrong),scale=err(rescaled),law=err(law),
                transfer_error=ordinary_error,max_all=maximum,total=len(full)*len(x),
                ratio_error=float(max(abs(d-log_ratios))),ratios=log_ratios.tolist(),
                inferred=list(map(float,d)),fields=mapped,actual=actual.tolist(),
                min_modulus=float(np.linalg.norm(x,axis=2).min()),observed=pin("observed.json"))
    print({k:v for k,v in report.items() if k not in ("actual","ratios","inferred")})
    save("transfer",report)


if __name__=="__main__":
    release()
    compare()
