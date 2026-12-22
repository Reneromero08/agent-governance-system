"""Independent spectral and mesh checks on the hidden-degree test.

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

import check as V
from collections import Counter


@cache
def base(p,j):
    V.points.append(acb(arb("0.5"),arb("0.17")+2*arb.pi()/arb(p).log()*j/64))
    return V.completed(11,5,1,len(V.points)-1),V.points[-1]


def verify():
    need(sha256(Path("counts.json").read_bytes()).hexdigest()=="d7c2a62da7a28ec82605282a4c44d7f305c35dcd3922efbd97115060faa3a273","seal")
    a,_,_=V.independent(11,5,1)
    keys=read("spin_keys")
    P=[2,3,5,7,11,13,17]
    need(sorted(keys)==[[0,0,1],[2,16,1],[3,3,-1],[5,10,1],[7,15,-1],
                        [11,7,1],[13,12,-1],[17,5,1]],"roster")
    best=Counter()
    tally=Counter()
    missed=[]
    for key,record,result in zip(keys,read("spins"),read("counts"),strict=True):
        r,d,sign=key
        for p,row,out in zip(P,record,result,strict=True):
            expected=d if r==p else 0
            refs=[q for q in (17,13,11,7) if q!=p][:3]
            for q,v in zip(refs,out["votes"],strict=True):
                speed=16+4/(arb(p).sqrt()-1)+4*arb(q).log()/arb(p).log()/(arb(q).sqrt()-1)
                drift=8*(1/arb(q).sqrt()).asin()
                need(speed<32 and drift<arb.pi(),"mesh")
                best["speed"]=max(best["speed"],float(speed.upper()))
                best["drift"]=max(best["drift"],float(drift.upper()))
                if q!=r:
                    tally["clean"]+=1
                    if v and v[0]==expected:
                        tally["clean_correct"]+=1
                        best["observed_drift_turns"]=max(best["observed_drift_turns"],abs(v[1]-expected))
                else:
                    tally["dirty"]+=1
                    tally["dirty_wrong"]+=int(not v or v[0]!=expected)
            tally["periods"]+=1
            if out["p"]!=p or out["count"]!=expected:
                missed.append([key,p,out["count"]])
            need(len(row)==65,"points")
            for j,ticks in enumerate(row):
                b,s=base(p,j)
                h=1 if not r else 1+sign*acb(0,-arb(r).log()*s.imag*d).exp()
                for q,raw in zip([p]+refs,ticks,strict=True):
                    u=acb(q)**(-s)
                    det={11:0,5:0}.get(q,1 if q%5 in (1,4) else -1)
                    truth=b*(1-a[q]*u+det*u*u)*(1 if q==r else h)
                    err=abs(truth-acb(*raw)/10**24)
                    need(err<arb("1e-18"),"wrong packet")
                    best["wire"]=max(best["wire"],float(err.upper()))
                    tally["wire"]+=1
    return dict(tally=dict(tally),worst=dict(best),missed=missed)


if __name__=="__main__":
    result=verify()
    print(result)
    save("spin_result",result,"--check" in sys.argv)
