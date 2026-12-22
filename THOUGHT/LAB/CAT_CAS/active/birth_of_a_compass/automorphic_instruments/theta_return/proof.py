"""Independent rank witnesses on the original paired samples and divisor counts.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes
"""
from common import *
from math import gcd
from functools import lru_cache

@lru_cache(None)
def primitive(q):
    odd=sum(gcd(a,q)==1 for a in range(1,q//2+1))
    return odd-sum(primitive(e) for e in range(1,q) if q%e==0)

def check(q,r,row,data):
    x,y=data
    m=len(r)
    d=m-primitive(q)
    need(d==len(row["ask"]) and row["k"]==3,"geometry")
    # Before row reductions, take a full square minor from the stacked matrix.
    # The selected bottom rows and extra columns are the proposed witnesses.
    logs=[]
    for k in range(7):
        extra=row["columns"] if k==3 else list(range(m))
        ids=row["ask"] if k==3 else list(range(m))
        M=[]
        g=grid(m)
        for j in list(range(m))+[m+i for i in extra]:
            M.append([observation(t) for t in x[j]]+
                     [observation(y[j][i])/g[j]**(arb(k)/2) for i in ids])
        t=abs(arb_mat(M).det())
        need(t>0,"lower rank bound")
        logs.append(int((t.log()/arb(10).log()).lower().floor().unique_fmpz()))
    return dict(q=q,d=d,lower_log10=logs)

if __name__=="__main__":
    out=[check(q,r,l,v) for (q,r),l,v in zip(get("secret"),get("law"),get("panels"),strict=True)]
    print("certified",7*len(out),"minors")
    record("minors",out)
