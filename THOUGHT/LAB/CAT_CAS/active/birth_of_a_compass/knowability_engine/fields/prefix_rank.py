"""Verify the dimension of every conditional fit at the actual first 26 heights.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as F
import numpy as np
from records import S,groups,big,triples,supports,operator,require,pin,emit


def certify():
    raw,_=operator()
    P=1<<43
    proofs=[]
    for k,idx in enumerate(supports):
        mat=[[S]*len(idx)]+[[row[i] for i in idx] for row in raw[:52]]
        if k==big:
            # Adding one field indicator certifies an actual changing total.
            mat.append([int(groups[i]==triples[k][0])*S for i in idx])
        require(len(mat)>=len(idx),"another line")
        M=np.array(mat,dtype=object)
        W=np.array([[round(float(t)*P) for t in r] for r in
                    np.linalg.pinv(np.array(mat,float)/S)],dtype=object)
        delta=W@M-np.eye(len(idx),dtype=object)*(P*S)
        bound=F(max(sum(abs(r)) for r in delta)+
                len(idx)*max(sum(abs(r)) for r in W),S*P)
        require(bound<1,"rank not certified")
        proofs.append(dict(support=k,size=len(idx),with_total=(k==big),defect=str(bound)))
    print("certified",len(proofs),"prefix systems",max(float(F(t["defect"])) for t in proofs))
    emit("prefix_rank",dict(waves=pin("waves"),systems=proofs,scale=P))


if __name__=="__main__":
    certify()
