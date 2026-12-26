"""Certify the collision for the true infinite functions by an integer right inverse bound.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from records import S,H,E,U,require,operator,pin,load,emit,supports,groups
import numpy as np
from fractions import Fraction as F


def check():
    rows,_=operator()
    data=load("obstruction")["result"]
    left,right=(supports[k] for k in data["pair"])
    require(set(left).isdisjoint(right),"overlap")
    w=np.array([data["x"][i] for i in left]+[data["y"][i] for i in right],dtype=object)
    require(min(w)>0 and sum(w)==2*H,"interior")
    for side,ind in (("x",left),("y",right)):
        v=data[side]
        require(sum(v)==sum(v[i] for i in ind)==H and min(v)>=0,"mass")
        for j,row in enumerate(rows):
            off=abs(sum(x*y for x,y in zip(row,v))-data["common"][j]*H*(S//U))
            require(2*E*(off+H)<H*S,"independent noisy reply")
    n=len(left)+len(right)
    mat=np.array([[S]*len(left)+[0]*len(right),[0]*len(left)+[S]*len(right)]+[
        [r[i] for i in left]+[-r[i] for i in right] for r in rows],dtype=object)
    target=np.array([S,S]+[0]*58,dtype=object)
    P=1<<42
    B=np.array([[round(float(q)*P) for q in row] for row in
                np.linalg.pinv(np.array(mat,float)/S)],dtype=object)
    bnorm=F(max(sum(abs(row)) for row in B),P)
    residual=F(max(abs(mat@w-target*H)),S*H)
    error=mat@B-np.eye(60,dtype=object)*(S*P)
    defect=F(max(sum(abs(row)) for row in error),S*P)

    def correction(eta):
        d=defect+n*eta*bnorm
        require(d<1,"no contraction")
        # norm infinity on vectors, row-sum on matrices, mass two
        return bnorm*(residual+2*eta)/(1-d)
    floor=F(min(w),H)
    actual=correction(F(1,S))
    require(actual<floor,"sign loss")
    # Sufficient radius for the entire box of alternate response matrices.
    radius=(floor*(1-defect)-bnorm*residual)/(bnorm*(2+n*floor))
    require(radius>F(1,S) and correction(radius/2)<floor,"stability")
    largest=max(sum(data[side][i] for i,g in enumerate(groups) if g==k)
                for side in ("x","y") for k in range(7))
    print("defect",float(defect),"inverse",float(bnorm),"correction",float(actual),
          "positive",float(floor),"open radius",float(radius),flush=True)
    return dict(left=len(left),right=len(right),constraints=len(mat),
                infinity_norm=str(bnorm),defect=str(defect),residual=str(residual),
                correction=str(actual),floor=str(floor),radius=str(radius),
                max_share_lower=str(F(largest,H)-20*actual),scale=P,right_inverse=B.tolist())


if __name__=="__main__":
    emit("exact",dict(obstruction=pin("obstruction"),proof=check()))
