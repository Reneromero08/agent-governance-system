"""Rebuild the paths and check every rival and separator without an LP solver.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from ledger import read,pin,need,save,S,E
from fractions import Fraction as F
from itertools import combinations
import numpy as np

H=2**51


def check_single(c,a,b,rows):
    # Independent integer checks on original, unrounded projected rows.
    # Each stored tuple is (sum of integer multiples, divisor, amplification,
    # site-wide upper bound for the raw coordinate error in units of 1/S).
    X=[]
    err=[]
    for values,k,n,e in rows:
        X.append([round(F(q,k)) for q in values])
        err.append((n*e+k-1)//k+int(k!=1))
        need(n<=2*k and k>0,"row loss")
    if c["status"]=="separated":
        weights=c["w"]
        need(len(weights)==len(rows),"separator length")
        scores=[sum(p*u for p,u in zip(col,weights,strict=True)) for col in zip(*X)]
        low=min(scores[i] for i in a)
        high=max(scores[i] for i in b)
        tax=sum(abs(p)*e for p,e in zip(weights,err))
        need((low,high,tax)==(c["lo"],c["hi"],c["tax"]),"support extrema")
        need(low-high>2*tax,"insufficient")
        # Check directly against the ideal linear observable with no row rounding.
        gap=[]
        cost=F(0)
        exact=[F(0)]*len(scores)
        for w,(v,k,n,e) in zip(weights,rows):
            cost+=F(abs(w)*n*e,k)
            exact=[s+F(w*u,k) for s,u in zip(exact,v)]
        clear=min(exact[i] for i in a)-max(exact[i] for i in b)-2*cost
        need(clear>0,"unrounded")
        return dict(status="separated",unrounded_clearance=str(clear/(2**54*S)),
                    safety=float((clear+2*cost)/(2*cost)))
    need(c["status"]=="rival","unresolved prefix")
    x,y=c["x"],c["y"]
    need(len(x)==len(a) and len(y)==len(b) and sum(x)==sum(y)==H and min(x+y)>0,"masses")
    den=H*S
    z=x+[-k for k in y]
    cols=a+b
    maxoff=F(0)
    for v,k,n,e in rows:
        projected=abs(sum(v[i]*w for i,w in zip(cols,z)))
        maxoff=max(maxoff,F(projected+2*H*n,k*den))
    need(E*maxoff<1,"disk midpoint")
    # Perturbation of the exact linear equations in the spirit of E18.
    # Entries of M can move by 3/S. The rational residual and defect are
    # bounded by integer products. The floating inverse only selects a candidate.
    p=len(a)
    q=len(b)
    M=np.array([[S]*p+[0]*q,[0]*p+[S]*q]+
               [[r[i] for i in a]+[-r[i] for i in b] for r in X],object)
    m=len(M)
    L=1<<46
    B=np.array([[round(t*L) for t in row] for row in
                np.linalg.pinv(M.astype(float)/S)],object)
    bn=F(max(sum(abs(v)) for v in B),L)
    defect=F(max(sum(abs(v)) for v in M@B-np.eye(m,dtype=object)*S*L),L*S)
    residual=F(max(abs(M@np.array(x+y,object)-np.array([den,den]+[0]*(m-2),object))),den)
    d=defect+F(3*(p+q),S)*bn
    bound=bn*(residual+F(6,S))/(1-d) if d<1 else F(1)
    pos=F(min(x+y),H)
    return dict(status="rival",maxoff=str(maxoff),exact=bool(bound<pos),
                correction=str(bound),minimum=str(pos),defect=str(d),dimension=p+q-m)


def check():
    cert=read("certificates")
    for name,digest in cert["sources"].items():
        need(pin(name)==digest,"parent")
    sites=read("observed")
    rule=read("rule")
    old=read("../fields/waves")
    ix=list(combinations(range(len(old["sizes"])),3))
    tags=[j for j,size in enumerate(old["sizes"]) for i in range(size)]
    a,b=[[i for i,j in enumerate(tags) if j in ix[t]] for t in cert["pair"]]
    need(not set(a)&set(b) and len(a)+len(b)==85,"support check")
    def pair(x,y,kind="both",index=None):
        peak=max(S,2+max(abs(c)+abs(d) for c,d in zip(x,y)))
        tax=(peak-1)//E+2
        if kind=="relation":
            u,v=x[index],y[index]
            return [([d*u-c*v for c,d in zip(x,y)],max(abs(u),abs(v)),abs(u)+abs(v),tax)]
        return [(x,1,1,tax)] + ([] if kind=="real" else [(y,1,1,tax)])
    raw=old["rows"]
    base=sum([pair(*raw[i:i+2]) for i in range(0,len(raw),2)],[])
    check_old=check_single(cert["old"],a,b,base)
    order=[24+k["step"] for k in rule["schedule"]]
    refs={24+k["step"]:sites["key"][k["ref"]] for k in rule["schedule"]}
    out={}
    for path,seq in cert["paths"].items():
        keys=list(range(25,41)) if path in ("first","gas") else order
        gas=path.startswith("gas")
        raw=sites["ordinary" if gas else "critical"]
        times=[k for k in keys if not gas or k%4!=0]
        need(times[:len(seq)]==[v["t"] for v in seq],"order")
        output=[]
        rows=base.copy()
        for c in seq:
            t=c["t"]
            rows+=pair(*zip(*raw[t-25]),path,refs[t])
            output.append(dict(t=t,**check_single(c,a,b,rows)))
        out[path]=output
    witness=read("../fields/obstruction")["result"]
    need(witness["pair"]==cert["pair"],"pair")
    v,k,n,e=pair(*zip(*sites["critical"][order[0]-25]),"relation",refs[order[0]])[0]
    loss=F(read("../fields/exact")["proof"]["correction"])
    separation=abs(sum(F((l-r)*u,H) for l,r,u in zip(witness["x"],witness["y"],v)))
    bound=(separation-loss*sum(abs(v[i]) for i in a+b)-2*e*n)/(k*S)
    need(bound>0,"focus")
    rivals=[check_old]+[x for p in out.values() for x in p if x["status"]=="rival"]
    total=sum(len(p) for p in out.values())+1
    print("total",total,"rivals",len(rivals),"exact",sum(t["exact"] for t in rivals),
          "witness",float(bound),"max correction",max(float(F(v["correction"])) for v in rivals))
    save("verified",dict(old=check_old,paths=out,witness=str(bound),
                         source=pin("certificates.json"),checked=total))


if __name__=="__main__":
    check()
