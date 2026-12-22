"""Verify every proposed formula in the opposite sector using integer images.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import *
from winding import Plus


def check(b,law):
    N=b["level"]
    d=law["d"]
    S=Plus(N)
    T=lru_cache(None)(S.action)
    K=Mat([row for row,val in zip(eye(d+1).tolist(),S.bound.entries()) if not val])
    need(K.nrows()==d and K*S.bound==Mat(d,1),"boundary")
    def M(n):
        return K*T(n)*K.transpose()
    H=sum((a*M(p) for p,a in b["word"]),Mat(d,d))
    D=Mat(d,d)
    for i,c in enumerate(law["trace_mixture"]):
        D+=Q(c)*H**i
    need(trace(D*M(2))==1,"normalization")
    need(all(not trace(D*M(n)) for n in range(1,law["first"],2)),"witness leakage")
    V=Mat([M(n).entries() for n in law["indices"]])
    need(V.rank()==d and (Mat([[Q(x) for x in law["coeff"]]])*V).entries()==M(2).entries(),"formula")
    for tie in law["ties"]:
        E=M(3)-tie["at3"]*eye(d)
        need(d-E.rank()==tie["size"],"third")
        for p,label in [(2,"T2"),(tie["choice"],"response")]:
            # Characteristic polynomial on the joint subspace via complementary quotient.
            R,n=E.rref()
            B=Mat(R.tolist()[:n])
            L=B*M(p)*B.transpose()*(B*B.transpose()).inv()
            need(L*B==B*M(p) and str(M(p).charpoly()//L.charpoly())==tie[label],"tie")
    return dict(N=N,rank=d,last=law["first"],sharp=True,weight_sum=str(sum(abs(Q(x)) for x in law["coeff"])))


if __name__=="__main__":
    out=[check(b,x) for b,x in zip(load("signals"),load("prefix"),strict=True)]
    print(out)
    save("sharp",out)
