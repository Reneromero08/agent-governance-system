"""All pairs of three-value intervals, without estimated coefficients.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compare incomplete spatial waves and complex gas across different arithmetic levels
OFF-FRAME: odd theta systems, calibrated norms, completed gas, signed coordinates, common spectral arguments
"""
from fractions import Fraction as F
from itertools import combinations
from data import *

def compute():
    centers=get("../picard_tail301/centers301")
    need(len(centers)==16,"centers")
    eps=F(2,2**39)*(1+F(2,38))
    t=(1+eps)*(1+F(1,10**10))-1
    fee=((1+t)/(1-t))**2-1
    raw=[]
    for i,c in enumerate(centers):
        for h in [0,4,8,12,16]:
            r=F(c)
            x=F(1,10**10)
            need(r>x,"positive")
            R=lambda y:1+4*(83+h)/((82+h)**2+y*y)
            raw.append((i,h,R(r+x)*(1-fee),R(r-x)*(1+fee)))
    def check(rows):
        gaps=[(max(a[2]-b[3],b[2]-a[3]),a[0:2],b[0:2]) for a,b in combinations(rows,2)]
        gap,x,y=min(gaps)
        return dict(pairs=len(gaps),overlap=[[list(u),list(v)] for z,u,v in gaps if z<=0],
                    closest=[list(x),list(y)],floor=(gap*10**16).__floor__())
    return dict(certified=check(raw[:35]),all_conditional=check(raw),radius=str(fee),
                bounds=[[i,h,str(x),str(y)] for i,h,x,y in raw])

if __name__=="__main__":
    result=compute()
    print(result["certified"],result["all_conditional"])
    record("radial",result)
