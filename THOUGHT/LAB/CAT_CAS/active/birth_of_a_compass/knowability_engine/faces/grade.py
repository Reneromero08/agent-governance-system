"""Score the sealed calls and compare calibrated consistency and concentration.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: sealed calls, release and calibrated inverse certificates.
VERIFICATION INPUTS: regenerated recipes, integer ranks, private field identities.
"""
from math import log2
from fractions import Fraction as F
from hashlib import sha256
from flint import fmpz_mat as Z
from ledger23 import need,read,pin,save,S,T,E
from release import generate,Q
from source import arithmetic,M

TAU=F(1,512)


def band(z,e,n):
    lo=max(F(1,n),z-e)
    hi=min(F(1),z+e)
    need(lo<=hi,"empty purity interval")
    return dict(estimate=str(z),radius=str(e),H2=[-log2(hi),-log2(lo)])


def reader(p,private,V):
    l,r=private["left"],private["right"]
    L,R=Z(l["inverse"]),Z(r["inverse"])
    n=L.nrows()
    dl,dr=F(l["defect"]),F(r["defect"])
    a,b=F(l["row"]),F(r["row"])
    dx,dy=dl+a*F(E,T),dr+b*F(E,T)
    need(dx<TAU/2,"left calibration")
    dj=dl+dr+dl*dr+a*b*F(E,T)
    allow=2*dx+(1+dx)*F(4,S)
    trace=F(r["least"])>0
    need(trace==(p==0),"panel calibration")
    rules=dict(left_error=str(dx),cell_limit=str(allow),right_valid=trace,
               right_error=str(dy) if trace else None,joint_error=str(dj) if trace else None)

    def check(raw):
        y=Z(raw.tolist())
        X=L*y
        u=[int(X[i,0]) for i in range(n)]
        x=[F(v,Q*T) for v in u]
        direct=sum(t>TAU/2 for t in x)
        z=sum(t*t for t in x)
        ez=2*dx+n*dx**2
        # Extra dictionary-aware check. Works even when only L exists.
        residual=max(abs(int(X[i,j])*S-u[i]*int(V[j,i])) for i in range(n) for j in range(M))
        error=F(residual,Q*T*S)
        out=dict(count=direct,positive=sum(t>dx for t in x),purity=band(z,ez,n),
                 cell_error=str(error),cell_reject=error>allow,trace_reject=None)
        if trace:
            J=X*R.transpose()
            den=Q*Q*T
            off=F(max(abs(int(J[i,j])) for i in range(n) for j in range(n) if i!=j),den)
            diag=[F(int(J[i,i]),den) for i in range(n)]
            reject=(off>dj or min(diag)<-dj or max(diag)>1+dj or abs(sum(diag)-1)>n*dj)
            out.update(off_error=str(off),trace_reject=reject)
            if not reject:
                v=R*Z([[int(t)] for t in raw[0]])
                cross=sum(F(int(v[j,0]),Q*T)*x[j] for j in range(n))
                out["trace"]=band(1-sum(diag)+cross,n*dj+dx+dy+n*dx*dy,n)
        return out
    return rules,check


def verify_legal(y,cols,item,blind,score,defect):
    n=cols.shape[2]
    ids,w=item["ids"],item["w"]
    k=len(ids)
    total=sum(w)
    standard=item["kind"]=="valid"
    need((min(w)*512>=total)==standard,"floor")
    # Recheck the raw intervals including the twin, without int64 products
    # of the huge weights. Its extra feature differs by at most two.
    base,weights,extra=(ids,w,0) if standard else (ids[:-1],[1]*(k-1),F(2,1<<41))
    if not standard:
        need(len(set(w[:-1]))==1 and w[-1]*(1<<41)==total,"twin mass")
    ref=cols[:,:,base]@weights
    grid=sum(weights)*(S//T)
    slack=F(E,T)-F(int(max(abs(ref-grid*y).ravel())),grid*T)-F(4,S)-extra
    need(slack>0,"strict interior")
    true=F(sum(v*v for v in w),total**2)
    need(not score["cell_reject"] and not score["trace_reject"],"false rejection")
    for est in ("purity","trace"):
        if est in score:
            b=score[est]
            need(abs(true-F(b["estimate"]))<=F(b["radius"]),"purity certificate")
    r=k-int(bool(defect) and defect.issubset(ids))
    lo=blind["lower"]
    need(1<=lo<=r and score["positive"]<=k,"invalid lower")
    if standard:
        need(k<=blind["upper_promised"],"invalid upper")
        need(score["count"]==k,"direct support")
    return dict(k=k,rank=r,actual_H2=-log2(true),slack=str(slack),
                H0_at_least=log2(n-k+1),H0_at_most=log2(n-lo+1),
                H0_with_left_at_most=log2(n-score["positive"]+1))


def grade():
    need(pin("calls.json")=="072413cc9992a0aaad3a99505d474373bcbeec040b2c2e8b68e4695c3a1efbc2","seal")
    calls,public,private,structure=map(read,("calls","public","private","structure"))
    need(calls["contract"]==private["capture"]==pin("public.json"),"metadata")
    need(calls["reader"]==pin("observer.py") and structure["source"]==pin("private.json"),"versions")
    out=[]
    it=iter(calls["rows"])
    for p,cols,logs in arithmetic():
        info=public["panels"][p]
        truth=private["panels"][p]
        need(logs==truth["logs"],"source audit")
        n=info["n"]
        left,right=structure["panels"][p]
        need((left["rank"],right["rank"])==(n,n-p),"rank check")
        defect=set()
        if p:
            need(right["kernels"]==[[[3119,9,1],[3119,34,-1]]],"kernel")
            need(logs[0]["n"]==20 and logs[1]["d"]==3119 and logs[1]["n"]==34,"support")
            defect=set(range(20,54))
        rules,check=reader(p,truth,cols[0])
        rows=[]
        for i,((y,key),recipe,stamp) in enumerate(zip(generate(p,cols,logs),truth["recipes"],
                                                    info["digests"],strict=True)):
            need(sha256(y.astype("<i8").tobytes()).hexdigest()==stamp and key==recipe,"packet")
            b=next(it)
            score=check(y)
            row=dict(index=i,label=key["label"],kind=key["kind"],lower=b["lower"],
                     upper=b["upper_promised"],status=b["status"],calibrated=score)
            if key["kind"] in ("valid","twin"):
                row.update(verify_legal(y,cols,key,b,score,defect))
            rows.append(row)
        for t in rows:
            if t["kind"]=="twin":
                orig,=[r for r in rows if r["kind"]=="valid" and r["label"]==t["label"]]
                need(info["digests"][orig["index"]]==info["digests"][t["index"]],"twin")
        out.append(dict(n=n,rules=rules,rows=rows))
        print("panel",p,[(r["kind"],r["label"],r.get("rank"),r["lower"],r["upper"],
                          r["calibrated"]["cell_reject"],r["calibrated"]["trace_reject"])
                         for r in rows],flush=True)
    need(next(it,None) is None and len(out)==2,"coverage")
    save("grades",dict(panels=out,calls=pin("calls.json"),structure=pin("structure.json"),
                       grade=pin("grade.py")))


if __name__=="__main__":
    grade()
