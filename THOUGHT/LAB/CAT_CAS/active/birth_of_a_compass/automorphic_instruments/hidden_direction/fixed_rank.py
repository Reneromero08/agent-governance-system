"""Retrospective rank control with a single fixed pair of off-line heights.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space
OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles
"""
from flint import acb,arb
from spin import need,read,save
import sys


def check():
    full=prefix=0
    total=0
    for key in read("keys"):
        p,d,sign=key[3:6]
        n=d//2-int(d%2==0 and sign<0)
        roots=[]
        for i,t in enumerate(("0.4","1.4","2.6","0.9","3.4","1","2")):
            z=acb(p)**acb(0 if i<5 else arb(1)/4,-arb(t))
            x=z+1/z
            need(abs(z*z-1)>0 and all(not x.overlaps(a) for a in roots),"alias")
            roots.append(x)
            if i>=5:
                need(abs(x.imag)>0,"real")
                roots.append(x.conjugate())
            if i==4+(max(0,n-5)+1)//2:
                prefix+=int(len(roots)>=n)
                total+=i-4
        full+=int(len(roots)>=n)
    return dict(full=full,prefix=prefix,early_stop_points=total,full_points=2*len(read("keys")))


if __name__=="__main__":
    out=check()
    print(out)
    save("fixed_rank",out,"--check" in sys.argv)
