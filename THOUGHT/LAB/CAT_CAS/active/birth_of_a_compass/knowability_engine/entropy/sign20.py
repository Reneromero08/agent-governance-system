"""Post-test proof on the saved rivals. No new directions or observations.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B sign20.py --check
"""
from receipts import read,save,pin,need,S
from fractions import Fraction as F
import numpy as np

H=1<<51


def certify(block,task,audit):
    a,b=audit["sides"]
    k=audit["prices"]["raw"]
    point=task["costs"]["raw"]["tie"]
    need(task["costs"]["raw"]["low"]==k-1,"adjacent")
    v=np.array(point["x"]+point["y"],object)
    n=len(a)+len(b)
    m=2*k
    M=np.zeros((m,n),object)
    M[0,:len(a)]=S
    M[1,len(a):]=S
    rows=np.array(block[:k-1],object).transpose(0,2,1).reshape(m-2,n)
    M[2:]=rows[:,a+b]
    M[2:,len(a):]*=-1
    rhs=np.array([H*S,H*S]+[0]*(m-2),object)
    Q=1<<44
    B=np.array([[round(x*Q) for x in row] for row in
                np.linalg.pinv(M.astype(float)/S)],object)
    bn=F(max(abs(B).sum(axis=1)),Q)
    error=F(max(abs(M@B-S*Q*np.eye(m,dtype=object)).sum(axis=1)),S*Q)
    defect=error+n*bn/S
    need(defect<1,"inverse")
    residual=F(max(abs(M@v-rhs)),H*S)
    correction=bn*(residual+F(2,S))/(1-defect)
    pos=F(min(v),H)
    need(correction<pos,"interior")
    # Same support pair, first separating prefix. Lower-bound negative
    # mass required by any exact signed fit, in both mixtures together.
    u=task["costs"]["raw"]["separator"]["w"]
    X=np.array(block[:k],object).transpose(0,2,1).reshape(2*k,n)
    z=np.array(u,object)@X
    drift=sum(map(abs,u))
    span=max(max(z[g])-min(z[g]) for g in (a,b))
    floor=F(min(z[a])-max(z[b])-2*drift,span+2*drift)
    need(floor>0,"signed floor")
    return dict(cut=task["cut"],before=k-1,free_before=n-m,free_after=n-m-2,
                minimum=str(pos),correction=str(correction),defect=str(defect),
                min_negative_mass=str(floor))


def run():
    out=[]
    for block,panel,audit in zip(read("menu"),read("instruments")["panels"],
                                 read("audit")["panels"],strict=True):
        out.append([certify(block,t,a) for t,a in zip(panel["tasks"],audit["tasks"],strict=True)])
    results=sum(out,[])
    print("interior",len(results),"min weight",min(float(F(t["minimum"])) for t in results),
          "max change",max(float(F(t["correction"])) for t in results),
          "min negative",min(float(F(t["min_negative_mass"])) for t in results))
    for t in out[1][-2:]:
        print(t["cut"],float(F(t["min_negative_mass"])),float(F(t["correction"])))
    save("signs",dict(panels=out,measurements=pin("menu.json"),decisions=pin("audit.json")))


if __name__=="__main__":
    run()
