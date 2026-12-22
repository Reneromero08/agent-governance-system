"""Adjudicate only the six center enclosures by exact symbolic expansion.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space
OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles
"""
import sys,json
from pathlib import Path
from functools import cache
from itertools import combinations
from hashlib import sha256
from flint import arb,acb,ctx,arb_mat,acb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"blind_concurrence"))
import compass as C
from observe import read,save,guard,need,signal
ctx.prec=212

from itertools import product
from collections import Counter
import runpy

# The check module name also occurs in the earlier study. Read this file explicitly.
old=runpy.run_path(str(Path(__file__).with_name("check.py")))


def symbolic(d,mutant=False):
    # 8 times the perturbation, monomials indexed by the subset of five X's.
    # z (z^2-1) (z^2+1)^(d/2-7) product (1-X_j z+z^2).
    terms=[[(1,0,1)],[(0,0,1 if mutant else -1),(2,0,1)]]
    for j in range(5):
        terms.append([(0,0,1),(1,1<<j,-1),(2,0,1)])
    for j in range(d//2-7):
        terms.append([(0,0,1),(2,0,1)])
    total=Counter()
    for row in product(*terms):
        h=mask=0
        c=1
        for u,v,w in row:
            h+=u
            mask+=v
            c*=w
        total[h,mask]+=c
    if not mutant:
        need(all(total[i,m]==-total[d-i,m] for i in range(d+1) for m in range(32)),"anti")
    return [total[d//2,m] for m in range(32)]


def verify():
    report=read("result")
    need(report["errors"]=={"coordinates":6},"unaccounted failure")
    for d in (14,16):
        need(not any(symbolic(d)) and any(symbolic(d,True)),"central polynomial")
    fixed=[]
    checked=0
    for i,(key,z) in enumerate(zip(read("keys"),read("prediction"),strict=True)):
        p,d,sign,alt=key[3:]
        for j,(x,interval) in enumerate(zip(old["coefficients"](p,d,sign,alt),z["coeff"],strict=True)):
            box=old["V"].rect([interval,[0,0]])
            if not box.contains(acb(x)):
                need(d in (14,16) and sign==-1 and alt==1 and j*2==d,"unexpected")
                need(x.contains(0) and interval==[0,0],"overlap")
                need(not any(symbolic(d)),"not identically zero")
                fixed.append([i,d,j])
            checked+=1
    need(len(fixed)==6 and checked==report["counts"]["coordinates"],"scope")
    return dict(direct=checked-6,exact_center=fixed,all=checked,changed_sign_detected=True)


if __name__=="__main__":
    out=verify()
    print(out)
    save("centers",out,"--check" in sys.argv)
