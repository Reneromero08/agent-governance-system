"""Identify independent prime directions without a supplied clean mask.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: detect interacting prime directions by finite differences and transfer the cut
OFF-FRAME: bounded multiaffine integer dilation family, five primes, one unused axis, deleted series oracle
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

P=[2,3,5,7,11]
pairs=list(combinations(P,2))
err=arb(0,arb("1e-80").upper())
def decode(row):
    return [acb(*z)/10**87+acb(err,err) for z in row]


def plan(row):
    z=decode(row)
    one=dict(zip(P,z[:5],strict=True))
    two=dict(zip(pairs,z[5:],strict=True))
    need(all(abs(v)>0 for v in two.values()),"opening pole")
    ratios={(i,j):one[i]*one[j]/v for (i,j),v in two.items()}
    stars=[]
    for p in P:
        vs=[v for pair,v in ratios.items() if p in pair]
        if all(a.overlaps(b) for a,b in combinations(vs,2)):
            stars.append(vs)
    need(stars,"no common value")
    # Every passing star includes a correct edge. Its hull encloses F.
    F=stars[0][0]
    for v in stars[0][1:]:
        F=F.union(v)
    linked=[]
    for (i,j),v in two.items():
        gap=abs(F*v-one[i]*one[j])
        if gap>0:
            linked.append([i,j])
        else:
            need(gap<arb(2)**(-210),"unresolved link")
    cut=next([i,j] for i,j in pairs if [i,j] not in linked)
    return dict(ask=cut,linked=linked,stars=len(stars))


def predict(row):
    out=[]
    for block in row:
        a,b,c=decode(block)
        need(abs(c)>0,"target pole")
        y=a*b/c
        v=[int((x.mid()*10**60).floor().unique_fmpz()) for x in (y.real,y.imag)]
        need(abs(y-acb(*v)/10**60)<arb("1e-50"),"precision")
        out.append(v)
    return out


if __name__=="__main__":
    replay="--check" in sys.argv
    name,out,fn={"choose":("gas","requests",plan),"predict":("reply","predictions",predict)}[sys.argv[1]]
    guard([name,out] if replay else [name],out)
    save(out,list(map(fn,read(name))),replay)
