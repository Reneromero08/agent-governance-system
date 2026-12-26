"""Independent rank and interior checks using the integer matrix certificates.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from records import operator,load,pin,emit,require,groups,S,H,supports
from fractions import Fraction as Q
import numpy as np


def check():
    table,_=operator()
    f=load("obstruction")["result"]
    cert=load("exact")["proof"]
    a,b=[list(supports[i]) for i in f["pair"]]
    require(set(groups[j] for j in a).isdisjoint(groups[j] for j in b),"fields")
    W=[f["x"][j] for j in a]+[f["y"][j] for j in b]
    B=cert["right_inverse"]
    P=cert["scale"]
    n=len(W)
    require(sum(W[:len(a)])==sum(W[len(a):])==H and min(W)>0,"simplex")
    R=Q(0)
    defect=Q(0)
    norm=Q(max(sum(map(abs,t)) for t in B),P)
    require(len(B)==n and all(len(row)==60 for row in B),"shape")
    for i in range(60):
        if i<2:
            row=[S*(1-i)]*len(a)+[S*i]*len(b)
        else:
            row=[table[i-2][j] for j in a]+[-table[i-2][j] for j in b]
        matrix_error=sum(abs(sum(q*t for q,t in zip(row,col))-(i==j)*S*P)
                         for j,col in enumerate(zip(*B)))
        defect=max(defect,Q(matrix_error,S*P))
        R=max(R,abs(Q(sum(v*w for v,w in zip(row,W)),S*H)-int(i<2)))
    p=Q(min(W),H)
    radius=(p*(1-defect)-norm*R)/(norm*(2+n*p))
    eta=Q(1,S)
    denom=1-defect-n*eta*norm
    change=norm*(R+2*eta)/denom
    require(defect<1 and denom>0 and radius==Q(cert["radius"])>eta and
            change==Q(cert["correction"])<p,"open intersection")
    ranks=[]
    for cols in (a,b):
        m=np.array([[S]*len(cols)]+[[r[i] for i in cols] for r in table],dtype=object)
        L=np.array([[round(P*float(v)) for v in row] for row in
                    np.linalg.pinv(np.asarray(m,float)/S)],dtype=object)
        e=L@m-np.eye(len(cols),dtype=object)*(P*S)
        delta=Q(max(sum(abs(row)) for row in e),P*S)
        gain=Q(max(sum(abs(row)) for row in L),P)
        margin=(1-delta)/(gain*len(cols))
        require(margin>eta,"individual affine rank")
        ranks.append(dict(rank=len(cols),defect=str(delta),norm=str(gain),
                          radius=str(margin)))
    dim=n-60
    print("independent ranks",ranks[0]["rank"],ranks[1]["rank"],
          "dimension",dim,"common radius",float(min(radius,*(Q(t["radius"]) for t in ranks))))
    return dict(exact=pin("exact"),dimension=dim,ranks=ranks,
                common_radius=str(min(radius,*(Q(t["radius"]) for t in ranks))))


if __name__=="__main__":
    emit("rank",check())
