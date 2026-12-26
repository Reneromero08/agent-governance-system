"""Rebuild margins and rival replies independently with rational arithmetic.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from fractions import Fraction as F
import numpy as np
from archive import read,save,pin,need,S,E

N=1<<51
G=1<<32
Q=1<<56
T=1<<24


def view(block,plan,language):
    # Each triple gives an exact numerator row, its denominator, and a
    # worst-case error numerator including the final half-unit rounding.
    rows=[]
    for j,site in enumerate(block):
        peak=max(2+max(abs(x)+abs(y) for x,y in site),S)
        e=(peak-1)//E+2
        if language=="full":
            rows.extend([(list(r),1,e) for r in zip(*site)])
        else:
            u,v=plan["axes"][language][j]
            need(max(abs(u),abs(v))==G,"unnormalized")
            rows.append(([u*x+v*y for x,y in site],G,(abs(u)+abs(v))*e+G//2))
    return rows


def check_claim(z,rows,a,b):
    if z["status"]=="rival":
        x,y=z["x"],z["y"]
        need(len(x)==len(a) and len(y)==len(b) and sum(x)==sum(y)==N and min(x+y)>=0,"masses")
        d=x+[-v for v in y]
        for r,k,_ in rows:
            gap=abs(sum(r[i]*u for i,u in zip(a+b,d,strict=True)))
            # Absolute raw center error <= 1, projected error <= 2, per side.
            need(E*(gap+4*k*N)<k*N*S,"invalid rival pair")
        return
    need(z["status"]=="separated","unresolved")
    coeff=z["w"]
    k=rows[0][1]
    need(all(p[1]==k for p in rows),"mixed units")
    e=sum(abs(v)*r[2] for v,r in zip(coeff,rows,strict=True))
    values=[sum(v*w for v,w in zip(col,coeff)) for col in zip(*(x[0] for x in rows))]
    mid=(z["lo"]+z["hi"])*k
    need(2*(min(values[i] for i in a)-e)>mid>2*(max(values[i] for i in b)+e),"threshold")


def exact_tie(z,rows,a,b):
    # An exact interior witness in the continuous pre-rounding response.
    n=len(a)+len(b)
    m=len(rows)+2
    R=S*G
    M=np.zeros((m,n),object)
    M[0,:len(a)]=R
    M[1,len(a):]=R
    M[2:]=np.array([v[0] for v in rows],object)[:,a+b]
    M[2:,len(a):]*=-1
    L=1<<44
    B=np.array([[round(u*L) for u in row] for row in np.linalg.pinv(M.astype(float)/R)],object)
    norm=F(max(abs(B).sum(axis=1)),L)
    defect=F(max(abs(M@B-L*R*np.eye(m,dtype=object)).sum(axis=1)),L*R)+norm*F(2*n,S)
    need(defect<1,"rank")
    start=z["x"]+z["y"]
    error=M@np.array(start,object)-np.array([R*N,R*N]+[0]*(m-2),object)
    correction=norm*(F(max(abs(error)),R*N)+F(4,S))/(1-defect)
    floor=F(min(start),N)
    need(correction<floor,"interior")
    return dict(correction=str(correction),weight=str(floor),dimension=n-m)


def continuous(block,parts,plan):
    # Check all columns of the affine map against the desired class image.
    # Accumulate a joint l1 bound and a worst accumulator bit count.
    result={}
    for lang in ("four","five"):
        W=plan[lang]
        cost=[0]*len(W)
        peakbits=[]
        for k,w in enumerate(W):
            budget=abs(w[0])*S
            for t,site in enumerate(block):
                u,v=w[2*t+1:2*t+3]
                bound=max(S,max(abs(x)+abs(y)+2 for x,y in site))
                e=1+(bound+E-1)//E
                cost[k]+=e*(abs(u)+abs(v))
                budget+=max(abs(u*x+v*y) for x,y in site)+e*(abs(u)+abs(v))
            peakbits.append(budget.bit_length()+1)
        outputs=[]
        for h,group in enumerate(parts):
            for i in group:
                col=[S]+sum([z[i] for z in block],[])
                errors=[]
                for k,row in enumerate(W):
                    target=F(1,5) if h==5 and lang=="four" else F(int(h==k))
                    fit=F(sum(u*v for u,v in zip(row,col,strict=True)),S*Q)
                    errors.append(abs(fit-target)+F(cost[k],S*Q)+F(1,2*T))
                outputs.append(errors)
        errors=[max(q) for q in zip(*outputs)]
        need(max(errors)<F(1,2),"register range")
        joint=2*sum(errors)
        result[lang]=dict(joint=str(joint),coordinate=list(map(str,errors)),
                          bits=max(peakbits))
        if lang=="four":
            d=max(errors)
            need(joint<F(1,10) and 60*d<1,"centroid")
        else:
            need(joint<F(1,8192),"contrast tolerance")
    return result


def audit():
    q=read("questions")
    need(q["origin"]==pin("recordings.json") and q["cuts"]==list(range(32,63)),"query")
    bounds=read("late_bounds")
    need(bounds["design"]==pin("language.json") and bounds["query"]==pin("questions.json"),"seal")
    results=[]
    for p,block in enumerate(read("../entropy/menu")):
        groups=read("../entropy/groups")["groups"][p]["parts"]
        plan=read("language")["plans"][p]
        estimates=continuous(block,groups,plan)
        saved=read("enclosures")["bounds"][p]
        for name in ("four","five"):
            need(estimates[name]["coordinate"]==saved[name],"bound drift")
        rows={k:view(block,plan,k) for k in list(plan["axes"])+["full"]}
        results_p={}
        for name in list(rows)+["early"]:
            data=rows[name if name!="early" else "principal"]
            failures=[]
            stats=Counter()
            for m,answers in zip(q["cuts"],bounds["scores"][p],strict=True):
                if name=="early" and m.bit_count()!=3:
                    continue
                claim=answers[name]
                a=sorted(i for j,g in enumerate(groups) if m>>j&1 for i in g)
                b=sorted(set(range(len(block[0])))-set(a))
                selected=data[:claim["k"]] if name=="early" else data
                check_claim(claim,selected,a,b)
                stats["LP"]+=claim["calls"]
                if claim["status"]=="separated":
                    stats["old" if m.bit_count()==3 else "new"]+=1
                else:
                    lost=dict(mask=m)
                    if name=="principal":
                        lost.update(exact_tie(claim,selected,a,b))
                    failures.append(lost)
            results_p[name]=dict(stats=dict(stats),lost=failures)
        print(p,{k:v["stats"] for k,v in results_p.items()},estimates["five"]["bits"],flush=True)
        results.append(dict(local=results_p,aggregate=estimates))
    save("verified21",dict(results=results,source=pin("late_bounds.json")))


if __name__=="__main__":
    audit()
