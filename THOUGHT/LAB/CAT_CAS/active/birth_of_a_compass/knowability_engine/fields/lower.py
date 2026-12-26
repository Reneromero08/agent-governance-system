"""One common reply function for every adaptive path of length at most 26.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from itertools import combinations
from math import comb
import numpy as np
from geometry import S,H,E,U,pin,emit,big,supports,operator,mass,split,require,raw


def run():
    rows,err=operator()
    c=list(supports[big])
    center=np.zeros(89)
    center[c]=1/54
    replies=raw(split(center),rows)
    matrix=np.asarray(rows,dtype=object)[:,c]
    A=np.array(matrix,float)/S
    count=valid=0
    best=None
    first=None
    worst_error=0
    bins=Counter()
    missed=[]
    for drop in combinations(range(29),3):
        idx=[i for i in range(58) if i//2 not in drop]
        V=np.vstack([np.ones(len(c)),A[idx]])
        z=np.linalg.svd(V,full_matrices=True)[2][-1]
        def side(d):
            w=center.copy()
            w[c]+=d*((1-1e-6)/54)/max(-d)
            return split(w)
        x,y=side(z),side(-z)
        values=np.array([[x[i],y[i]] for i in c],dtype=object)
        errors=matrix[idx]@values-np.asarray([replies[i]*(S//U)*H for i in idx],
                                               dtype=object)[:,None]
        e=max(abs(errors).flat)+H
        gap=max(abs(a-b) for a,b in zip(mass(x),mass(y)))
        count+=1
        worst_error=max(worst_error,e)
        bins[str(gap*1000//H)]+=1
        if 2*E*e>S*H or gap*4096<H:
            missed.append([list(drop),gap,e])
            continue
        valid+=1
        if best is None or gap<best["gap"]:
            best=dict(dropped=[j+1 for j in drop],x=x,y=y,gap=gap)
        if drop==(26,27,28):
            first=dict(x=x,y=y,gap=gap,common=replies[:52])
    require(count==comb(29,3) and first,"incomplete prefix")
    print("lower",valid,count,"min passing gap",best["gap"]/H,
          "worst fraction",2*E*worst_error/(S*H),"misses",len(missed))
    emit("lower",dict(waves=pin("waves"),valid=valid,total=count,missed=missed,
                      prefix=first,weakest=best,transcript=replies,worst=worst_error,
                      gap_per_thousand=dict(bins)))


if __name__=="__main__":
    run()
