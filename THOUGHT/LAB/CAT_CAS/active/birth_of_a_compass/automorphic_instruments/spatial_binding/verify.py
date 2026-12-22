"""Grade only after challenge and bits are sealed. Cross-check on separate formulas.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: choose a shared spatial measurement to challenge crossed gas records
OFF-FRAME: supplied copy model, local Hecke rule and coherent spatial projection
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import read,save,need,guard
from flint import ctx,arb,acb
from itertools import product
ctx.prec=192
check=sys.argv[1:]==["--check"]
need(check or not sys.argv[1:],"args")

from collections import Counter
import audit
from receiver import reading,coeff
ctx.prec=224


def validate_gas(arms,rows):
    count=0
    for p,arm,key in zip((3,5),arms,rows,strict=True):
        for values,(d,r,u,v,w) in zip(arm,key,strict=True):
            t1=audit.theta(d,r,p)
            t2=t1*t1-audit.theta(d,r,p*p)
            need(len(values)==5,"read count")
            for k,z in enumerate(values):
                t=audit.time(p,k)
                x=audit.wave(p,t)/arb(p).sqrt()
                pred=audit.base(d,r,p,k)*(1-t1*x+t2*x*x)
                pred*=1+(v if p==3 else u)*audit.wave(15//p,t)
                need(abs(pred-audit.packet(z))<arb("1e-18"),"independent gas")
                count+=1
    return count


def verify_endpoint(src,z,k,turn):
    d,r,u,v,w=src
    ell,U,V,s,t=z
    a=audit.theta(d,r,3)/arb(3).sqrt()
    b=audit.theta(d,r,5)/arb(5).sqrt()
    need(abs(a-arb(s)/10**6)<arb("1e-5") and abs(b-arb(t)/10**6)<arb("1e-5"),"trace")
    anchor=[audit.theta(d,r,n) for n in (ell,ell**2)]
    need(sum(x*x for x in anchor)>arb("0.7499999"),"anchor")
    for m,x in zip((ell,ell**2),anchor):
        for j,y in zip((1,3,5,15),(1,a+u,b+v,a*b+b*u+a*v+w)):
            need(abs(coeff(src,m*j)-arb(j).sqrt()*y*x)<arb("1e-45"),"shell")
    amp,cost=reading(tuple(src),tuple(z),k,turn)
    expected=abs((u-U)+(v-V)+k*(w-U*V))
    need(abs(amp-expected*sum(x*x for x in anchor).sqrt())<arb("0.001"),"response")
    return expected!=0,float(amp.lower()-cost.upper()/100) if expected else float(amp.upper()+cost.upper()/100)


def grade(key,packets,table,bits,k,turn):
    left,right=key
    stats=Counter()
    hi=0
    lo=100
    singles=0
    gas=validate_gas(packets,key)
    need(len(table)==len(bits)==len(left),"rows")
    for i,x in enumerate(left):
        need(len(table[i])==len(bits[i])==len(right),"cols")
        for j,y in enumerate(right):
            z=table[i][j]
            rec=bits[i][j]
            same=x[:2]==y[:2]
            need((z is not None)==same==(rec is not None),"clock")
            if not same:
                stats["different_base"]+=1
                continue
            need(z[1:3]==[y[2],x[3]],"gas candidate")
            inside=all(a[4]==a[2]*a[3] for a in (x,y))
            for idx,gain in enumerate((0,k)):
                for side,src in enumerate((x,y)):
                    bad,edge=verify_endpoint(src,z,gain,turn)
                    need(rec[idx][side]==int(bad),"independent endpoint")
                    if bad:
                        lo=min(lo,edge)
                    else:
                        hi=max(hi,edge)
            short,wide=rec
            need((not any(wide))==(inside and x==y),"product compatibility")
            need((not any(short))==(x[2:4]==y[2:4]),"six scope")
            if inside:
                if x==y:
                    stats["matched"]+=1
                    continue
                stats["crossed"]+=1
                stats["six_reject"]+=int(any(short))
                stats["eight_reject"]+=int(any(wide))
                stats["miss_left_only"]+=int(not short[0])
                stats["miss_right_only"]+=int(not short[1])
                stats["third_wave"]+=int(all(src[2:4]!=z[1:3] for src in (x,y)))
                if all(reading(tuple(src),tuple(z),0,turn,True)[0]<arb("0.5") for src in (x,y)):
                    singles+=1
            else:
                stats["outside"]+=1
                stats["outside_six_accept"]+=int(not any(short))
                stats["outside_eight_accept"]+=int(not any(wide))
                if not any(short):
                    stats["outside_identical" if x==y else "outside_crossed"]+=1
    need(singles and stats["miss_left_only"] and stats["miss_right_only"],"ablations")
    return dict(gas=gas,counts=dict(sorted(stats.items())),single_misses=singles,
                quiet_upper=round(hi+0.000001,6),alarm_lower=round(lo-0.000001,6))


if __name__=="__main__":
    f=read("filters")
    k,turn=f["radix"],f["quarter"]
    need((k,turn)==(3,1),"probe")
    out=[grade(*case,k,turn) for case in zip(read("truth"),read("packets"),f["banks"],read("bits"),strict=True)]
    need(out[1]["counts"]["outside_crossed"]>0,"counterexample")
    # Aligned phases can kill both anchors under a valid split local recurrence.
    x=(arb(5).sqrt()-1)/2
    need(abs(x+x*x-1)<arb("1e-50"),"phase control")
    # At 105 a change survives both masks and all current filters on d=19.
    for r in (2,4):
        need(all(z is None or z[0]==2 for row in f["banks"][1] for z in row),"support")
        need(max(15*2,15*4)<105 and 105%15==0 and audit.theta(19,r,1)==1,"escape")
    save("grade",out,check)
    print(out)
