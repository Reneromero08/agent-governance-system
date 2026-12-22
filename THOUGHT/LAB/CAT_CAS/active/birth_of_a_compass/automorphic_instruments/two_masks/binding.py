"""Post-test intervention using independent full values already used in the audit.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access
"""
from audit import load,base,packet,disk,time,wave,need
from flint import arb,acb,ctx
from itertools import product
from observe import save
import sys


def binding():
    ctx.prec=240
    key=load("key")
    factors=load("factors")
    hold=load("hold3")
    tags=[]
    worst=arb(0)
    for (d,r,u,v),f,y in zip(key,factors,hold,strict=True):
        t=time(3,5)
        z=wave(3,t)
        full=base(d,r,3,5)*(1+u*z)*(1+v*wave(5,t))
        # An independent read of the unmasked complex value at the left
        # source, with an additional public componentwise allowance.
        err=arb(0,arb("1e-18").upper())
        noise=acb(err,err)
        h=packet(y[0])+noise
        _,a,b=f["factors"][0]
        local=1+disk(a)*z/arb(3).sqrt()+disk(b)*z*z/3
        response=(((full+noise)*local/h-1)/z).real
        guess=int((response+arb("0.5")).floor().unique_fmpz())
        need(guess==u and abs(response-u)<arb("0.5"),"trit")
        tags.append(guess)
        worst=max(worst,abs(response-u).upper())
    same=reject=miss=0
    for i,j in product(range(len(key)),repeat=2):
        if key[i][:2]!=key[j][:2]:
            continue
        if tags[i]!=factors[j]["copy"][0]:
            need(key[i][2]!=key[j][2],"false rejection")
            reject+=1
        else:
            need(key[i][2]==key[j][2],"undetected change")
            same+=int(i==j)
            miss+=int(i!=j)
    return dict(good=same,changed_coordinate_rejected=reject,
                different_source_same_coordinate=miss,max_trit_error=float(worst))


if __name__=="__main__":
    check=sys.argv[1:]==["--check"]
    need(check or not sys.argv[1:],"args")
    ans=binding()
    save("binding",ans,check)
    print(ans)
