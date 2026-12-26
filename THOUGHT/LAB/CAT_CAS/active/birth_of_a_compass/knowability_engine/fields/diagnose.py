"""After grading only. Test whether two prefix-compatible triples can possibly
share a final reply by extrapolating the two real coordinates separately.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from records import load,emit,require,U,S,indices,supports,operator,pin
from fractions import Fraction as Q
import numpy as np


def check():
    rows,err=operator()
    observed=load("observed")["samples"]
    reader=load("answers")["packets"]
    fixed=load("grade")["cases"]["fixed"]
    out=[]
    for case in fixed:
        idx=case["id"]
        data=observed[idx][:52]
        record=reader[idx]
        a,b=record["before"]["survivors"]
        L=1<<40
        def predict(t,h):
            cols=supports[t]
            M=np.array([[r[i] for i in cols] for r in rows[:52]],dtype=object)
            target=np.array([rows[h][i] for i in cols],dtype=object)
            B=np.vstack([np.ones(len(cols)),M.astype(float)/S])
            values=np.linalg.lstsq(B.T,target.astype(float)/S,rcond=None)[0][1:]
            q=np.array([round(L*float(v)) for v in values],dtype=object)
            rem=target*L-q@M
            center=sum(v*x for v,x in zip(q,data))*(S//U)
            span=sum(abs(v)*x for v,x in zip(q,err))+err[h]*L
            return center+min(rem)-span,center+max(rem)+span
        clear=[]
        for h in range(52,58):
            x,y=predict(a,h)
            u,v=predict(b,h)
            clear.append(max(x-v,u-y))
        gaps=[Q(max(clear[i],clear[i+1]),L*S) for i in (0,2,4)]
        require(gaps[record["choice"]-27]<=0,"conflict with recorded witness")
        out.append(dict(case=idx,pair=[a,b],chosen=record["choice"],
                        clearance=list(map(str,gaps))))
        print(idx,record["choice"],[round(float(t),7) for t in gaps])
    return out


if __name__=="__main__":
    emit("diagnosis",dict(grade=pin("grade"),cases=check()))
