"""Retrospective falsifier for inferring a universal spacing from successful rows.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_compass").resolve()))
from core import *
from functools import reduce


def spacing(values):
    values=sorted(set(values))
    return reduce(gcd,[v-values[0] for v in values[1:]])


def main():
    faces=load("grade")
    refs={r["row"]:r["q"] for r in faces}
    rows={r["row"]:sorted(set(r["direct"])) for r in faces}
    first=[q[0] for i,q in rows.items() if len(q)==1 and next(
        a["group"] for a in faces if a["row"]==i)==0]
    step=spacing(first)
    base=min(first)
    need(step>0,"too few anchors")
    out=[]
    proofs=load("rivals")
    extra=load("extra")
    for i,row in rows.items():
        false=[p for p in proofs if p["row"]==i and not p["control"]]
        witnesses=[p["q"] for p in false if p["status"]=="witness"]
        exact=sorted(witnesses+[refs[i]])
        need(sorted([p["q"] for p in false]+[refs[i]])==row,"roster")
        need(all(0<abs(v-refs[i])<4 for v in witnesses),"spacing")
        extra_choices=sorted([p["q"] for p in extra if p["row"]==i and p["status"]=="witness"]+[refs[i]])
        out.append(dict(i=i,initial=row,exact=exact,extra=extra_choices,
                        coarse_filter=[v for v in row if (v-base)%step==0],
                        residue=[v for v in exact if (v-base)%step==0],
                        parity=[v for v in exact if (v-base)%2==0],
                        prime=[v for v in exact if all(v%k for k in range(2,isqrt(v)+1))]))
    ablation=[]
    for q in sorted(set(first)):
        remaining=[v for v in first if v!=q]
        m=spacing(remaining)
        ablation.append(dict(target=q,step=m,residue=min(remaining)%m,correct=(q-min(remaining))%m==0))
    print("inferred step",step,"ablation",ablation)
    print({k:sum(a[k]==[refs[a["i"]]] for a in out)
           for k in ("initial","exact","extra","coarse_filter","residue","parity","prime")})
    return dict(first=first,step=step,ablation=ablation,decisions=out)


if __name__=="__main__":
    save("spacing",main())
