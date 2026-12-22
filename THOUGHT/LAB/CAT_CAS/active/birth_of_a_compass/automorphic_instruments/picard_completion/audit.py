"""After grading, audit the cross-energy constraint with rational arithmetic only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the completion shift from independent gas and unfolded spatial measurements
OFF-FRAME: full Gaussian inputs, fixed pure harmonic, certified cusp windows
"""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import sys,json
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from residual import I,unpack,Z,check

def get(n):
    return json.loads(Path(n+".json").read_text())

def quotient(a,b):
    return ((a[0]*b[0]+a[1]*b[1])/(b[0]*b[0]+b[1]*b[1]),
            (a[1]*b[0]-a[0]*b[1])/(b[0]*b[0]+b[1]*b[1]))

def value(v):
    a,b,c,d=v
    return quotient(quotient(a,b),quotient(c,d))

def bound(pair,gas="L"):
    x,y=pair
    v=[unpack(z[k]) for z,k in [(y,"J"),(y,gas),(x,"J"),(x,gas)]]
    w=value(v)
    # Each variable enters the quotient as a complex multiple or its reciprocal.
    # Both real derivatives have constant sign if the complex derivative avoids both axes.
    for z in v:
        for d in quotient(w,z):
            check(d.l*d.h>0)
    corners=[value([t[j:j+2] for j in range(0,8,2)]) for t in product(*[(a.l,a.h) for z in v for a in z])]
    return [I(min(z[j] for z in corners),max(z[j] for z in corners)) for j in [0,1]]

def scale(pair,h,gas="L"):
    w=pair[0]
    k=F(1,2*(w["s"]+h)*w["t"])
    return bound(pair,gas)[1]*k

def crossed():
    a=get("opening")["data"]
    l,m,r=[bound(a[j:j+2]) for j in range(0,6,2)]
    x=I(max(l[0].l,r[0].l),min(l[0].h,r[0].h))
    y=I(max(-l[1].h,r[1].l),min(-l[1].l,r[1].h))
    c=(m[0]-x)/64
    check(c.l>0 and m[1].l<=0<=m[1].h)
    u=y/(16*c)-17
    h=-(-u.l//1)
    check(u.h//1==h)
    v=get("sealed")
    b=v[0]["data"][:2]
    d=v[1]["data"][2:4]
    hit=scale(d,h)
    alt=scale(d,h,"reverse")
    near=scale(b,h)
    opening=scale(a[4:6],h)
    check(alt.h<near.l and min(hit.h,near.h)>=max(hit.l,near.l))
    return dict(h=h,shift=u.box(),curvature=c.box(),training=opening.box(),four=near.box(),five=hit.box(),
                reverse=alt.box(),gap=int((near.l-alt.h)*Z),training_excludes=alt.h<opening.l)

if __name__=="__main__":
    out=crossed()
    print(out)
    if "--check" in sys.argv:
        check(out==get("audit"))
    else:
        with Path("audit.json").open("x") as f:
            f.write(json.dumps(out,separators=(",",":"))+"\n")
