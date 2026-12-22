"""A blind phase count with one potentially bad reference.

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

P=[2,3,5,7,11,13,17]
refs=lambda p:[q for q in (17,13,11,7) if q!=p][:3]


def vote(row,j):
    total=arb(0)
    prev=None
    for line in row:
        x=signal(line[0])*signal(line[j]).conjugate()
        if not abs(x)>0:
            return None
        # squaring instead of dividing by the conjugate preserves argument
        w=x*x
        if prev is not None:
            u=w*prev.conjugate()
            if not u.real>0 and u.imag.contains(0):
                return None
            total+=u.arg()
        prev=w
    turns=total/(2*arb.pi())
    n=round(float(turns.mid()))
    if not abs(turns-n)<arb(1)/2:
        return None
    return [n,float(turns.mid())]


def count(record):
    result=[]
    for p,row in zip(P,record,strict=True):
        need(len(row)==65,"mesh")
        votes=[vote(row,j) for j in (1,2,3)]
        vals=[v[0] for v in votes if v is not None]
        result.append(dict(p=p,votes=votes,count=next((x for x in vals if vals.count(x)>=2),None)))
    return result


if __name__=="__main__":
    replay="--check" in sys.argv
    guard(["spins","counts"] if replay else ["spins"],"counts")
    out=[count(x) for x in read("spins")]
    save("counts",out,replay)
