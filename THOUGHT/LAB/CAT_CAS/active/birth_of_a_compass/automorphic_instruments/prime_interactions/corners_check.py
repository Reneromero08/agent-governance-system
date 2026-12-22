"""Check predictions against independent Fourier recurrences and expand every dilation.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error corners_check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: identify the missing joint contribution using the logarithm of the series
OFF-FRAME: normalized constant coefficient, exact proper divisor data and vanishing joint log terms
"""
import sys
from pathlib import Path
from itertools import combinations
from functools import cache
from math import prod
from flint import acb,arb,ctx
base=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(base/"two_masks"))
from observe import read,save,guard,need
ctx.prec=416

from collections import Counter
from math import gcd
from itertools import product
import json
D=2310
T=[2310,4620,6930,11550]
U=[n for n in range(2,max(T)+1) if n%D and any(k%n==0 for k in T)]


@cache
def eta(level):
    K=max(T)
    e=[0]*K
    for d in {11:(11,1)*2,14:(7,2,14,1),15:(5,3,1,15)}[level]:
        for j in range(d,K,d):
            for i in range(j,K,j):
                e[i]-=j
    a=[0,1]
    for n in range(2,K+1):
        t=sum(a[i]*e[n-i] for i in range(1,n))
        need(t%(n-1)==0,"Fourier recurrence")
        a.append(t//(n-1))
    return a


def audit():
    score=Counter()
    roster=read("forms")
    need(len(roster)==len(set(map(str,roster)))==126,"roster")
    for (level,parts),row,guess in zip(roster,read("visible"),read("guesses"),strict=True):
        f=eta(level)
        terms=[]
        for k in range(len(parts)+1):
            for sub in combinations(parts,k):
                terms.append((prod(d for d,c in sub),prod(c for d,c in sub)))
        def fourier(n,terms):
            return sum(c*d*f[n//d] for d,c in terms if n%d==0)
        need(row==[fourier(n,terms) for n in U],"proper data")
        a=dict(zip(U,row,strict=True))
        shape="overlap" if len(parts)>2 else "split"
        for n,g in zip(T,guess,strict=True):
            target=fourier(n,terms)
            independent=prod(a[gcd(p*p,n)] for p in [2,3,5,7,11])
            score[shape+"_correct"]+=int(g==target)
            score[shape+"_nonzero"]+=int(target!=0)
            score[shape+"_baseline"]+=int(independent==target)
        for m in T[:2]:
            twin=terms+[(m,1)]
            need(all(a[n]==fourier(n,twin) for n in U),"visible change")
            need(all(fourier(n,terms)==fourier(n,twin) for n in T if n<m),"early")
            need(fourier(m,twin)-fourier(m,terms)==m,"twin")
            score["twins"]+=1
    return dict(score,inputs=len(U),maximum_index=max(T),forms=len(roster))


if __name__=="__main__":
    r=audit()
    print(r)
    save("joint_results",r,"--check" in sys.argv)
    need(r["split_correct"]==480 and r["overlap_correct"]==24 and r["twins"]==252,"failure")
    need(r["split_baseline"]+r["overlap_baseline"]<504,"no distinction")
