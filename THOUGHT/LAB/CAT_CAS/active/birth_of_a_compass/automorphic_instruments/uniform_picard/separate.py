"""Compare arithmetic and additional information on the complete remaining rival set.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock
"""
from adversary import equations,polys,measure,load,save,R,C,need,sys
from pathlib import Path


def propose(eq):
    import numpy as np
    from scipy.optimize import linprog
    M=np.array([[float(v.imag) for v in (x,1j*x,y,1j*y,d)] for d,x,y in eq])
    answer=linprog([0,0,0,0,-1],np.column_stack([M[:,:4],np.ones(len(M))]),
                   -M[:,4],bounds=(None,None),method="highs")
    need(answer.success,"no lp proposal")
    return [[round(float(t)*10**13) for t in row]
            for row in (answer.x[:4],-answer.ineqlin.marginals)]


def verify(eq,box,trial):
    A,B=polys([R(v)/10**13 for v in trial[0]])
    if abs(A)+abs(B)<1 and abs(B)>0 and all((d+x*A+y*B).imag<0 for d,x,y in eq):
        return "witness"
    U,V=polys(list(map(R,box)))
    w=trial[1]
    need(len(eq)==len(w) and min(w)>=0 and abs(U)+abs(V)<1,"positive branch")
    d,x,y=[sum(v*h for v,h in zip(col,w,strict=True)) for col in zip(*eq,strict=True)]
    if (d+x*U+y*V).imag>0:
        return "excluded"
    return "unresolved"


def combine(i,q,obs):
    train=load("blind")[i]
    times=[R(7)*(2*j-15)/20 for j in range(16)]
    data=train+[measure(z) for z in obs]
    times.extend(map(R,("-7.11","6.12","9.43")))
    out=[]
    for j,d in equations(data):
        x=C(0,-times[j]*R(q).log()/2).exp()
        out.append((d,d*x,d*x*x))
    return out


if __name__=="__main__":
    fits=load("forecast")
    key=load("key")
    test=load("test")
    rivals=load("rivals")
    need(all(d["status"]=="excluded" or
             (d["status"]=="witness" and not d["control"]) for d in rivals),"classification")
    need(all(r["q"]%4==1 for r in load("grade")),"reference")
    keep=[d for d in rivals if d["status"]=="witness"]
    unique={r["row"] for r in keep}
    answer=[]
    old=load("extra") if "--check" in sys.argv else None
    for k,r in enumerate(keep):
        i,q=r["row"],r["q"]
        eq=combine(i,q,test[key[i]])
        box=fits[i][0]["direct"][str(q)]["box"]
        trial=old[k]["trial"] if old is not None else propose(eq)
        outcome=verify(eq,box,trial)
        answer.append(dict(row=i,q=q,status=outcome,trial=trial))
        print(i,q,outcome)
    print("training ties",len(unique),"prime rivals",sum(r["prime"] for r in keep),
          "odd Gaussian residue rivals",sum(r["q"]%4==1 for r in keep))
    save("extra",answer)
