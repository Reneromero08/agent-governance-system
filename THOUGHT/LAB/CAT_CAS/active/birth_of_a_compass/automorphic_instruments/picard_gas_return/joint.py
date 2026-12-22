"""After the angular test, prove a consequence for the two recorded channels.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error read.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer both missing orientations from depleted Picard gas
OFF-FRAME: supplied full-level reflection, coprime products and spectrum
"""
import json,sys
from pathlib import Path
from hashlib import sha256
from flint import arb,ctx
from verify import need,solve,box


def fuse():
    ctx.prec=224
    raw = Path("panel.json").read_bytes()
    need(sha256(raw).hexdigest()=="045638267f9345d3feead6c8d06f1d65060035854a57953471c74291cb31a5d9","panel")
    out = []
    for d in json.loads(raw)["masks"]:
        p = d["p"]
        w = (2,-1) if p==5 else (3,-2)
        # Gaussian powers in small exact integers.
        def times(t,v):
            a,b = t
            c,h = v
            return (a*c-b*h,a*h+b*c)
        z = w
        for _ in range(2):
            z = times(z,z)
        v = times(z,z)
        r = solve(d,0)
        for branch in (1,-1):
            a = solve(d,branch)
            total = arb(p).sqrt()*r[0]
            diff = arb(p).sqrt()*a[1]*p**2/z[1]
            xy = (total**2-diff**2)/4
            total2 = p*r[1]-xy
            diff2 = p*a[3]*p**4/v[1]
            X = [(total+h*diff)/2 for h in (1,-1)]
            Y = [(total2+h*diff2)/2 for h in (1,-1)]
            out.append(dict(norm=p,branch=branch,prime=list(map(box,X)),square=list(map(box,Y)),
                            determinant=[box(x*x-y) for x,y in zip(X,Y)]))
    return dict(scale=10**12,rows=out)


if __name__=="__main__":
    v = fuse()
    path = Path("joint.json")
    if sys.argv[1:]==["--check"]:
        need(v==json.loads(path.read_text()),"joint")
    else:
        need(not sys.argv[1:],"arguments")
        path.write_text(json.dumps(v,indent=1)+"\n")
    print(v)
