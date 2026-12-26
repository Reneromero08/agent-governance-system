"""Certify nonzero analytic minors by exact residuals on the existing table.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import numpy as np
from common import S,T,read,save,check


def left(table):
    # Invert on the left for a tall table. A genuine entry lies within 1/S.
    a=np.array(table,dtype=object)
    x=np.linalg.pinv(np.array(a,float)/float(S))
    n=a.shape[1]
    b=np.array([[round(float(y)*T) for y in row] for row in x],dtype=object)
    defect=b@a-S*T*np.eye(n,dtype=object)
    err=int(max(np.abs(defect).sum(axis=1)+n*np.abs(b).sum(axis=1)))
    check(err<S*T,"rank not certified")
    return dict(rank=n,max_norm_e15=-(-err*10**15//(S*T)),left=b.tolist())


def witnesses(p):
    r=len(p["columns"])
    j=r//2
    lines=[[S]*r]+[[v[i] for v in row] for row in p["rows"][:j] for i in (0,1)]
    h=[S*int(g==p["groups"][0]) for g,_ in p["columns"]]
    return dict(full=left(lines),augmented=left(np.array(lines[:-2]+[h],dtype=object).T))


if __name__=="__main__":
    cert={k:witnesses(p) for k,p in read("bank16").items()}
    save("rank",cert)
    for k,v in cert.items():
        print(k,[(x["rank"],x["max_norm_e15"]) for x in v.values()])
