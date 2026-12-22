"""Infer all surviving integer quadratics. Test without refitting.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion
"""
from common import *
from itertools import product
def err(row,f):
    x=unpack(row["first"])
    y=unpack(row["second"])
    a,b,c=f
    return y-(a+b*x+c*x*x)
if __name__=="__main__":
    stage=sys.argv[1]
    train=stage=="train"
    names=[stage+str(n) for n in masks]
    out="law" if train else "validation"
    protect(names+([] if train else ["law"]),out)
    rows=[r for k in names for r in get(k)]
    if train:
        laws=[list(f) for f in product(range(-3,4),repeat=3)
              if all(err(r,f).contains(0) for r in rows)]
        print("survivors",laws)
        record(out,laws)
    else:
        laws=get("law")
        need(len(laws)==1,"no unique law")
        a,b,c=laws[0]
        data=[]
        for row in rows:
            e=err(row,laws[0])
            x=unpack(row["C"])
            y=unpack(row["C2"])
            w=unpack(row["W"])
            delta=y-(a+b*x+c*x*x)
            defect=delta-c*unpack(row["scale2"])*w*w
            data.append(dict(center=row["center"],p=row["p"],error=box(e),
                             agrees=e.contains(0),sharp=abs(e)<arb(3)/100,
                             shift_rejected=not e.contains(1),
                             even=box(delta),even_rejected=not delta.contains(0),
                             corrected=box(defect),restored=defect.contains(0)))
        record(out,data)
        print({k:sum(r[k] for r in data) for k in
               ["agrees","sharp","shift_rejected","even_rejected","restored"]})
