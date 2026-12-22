"""Fit the least polynomial compatible with the vertical stencil, then predict.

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
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *
ctx.prec=256

def normrow(v,gas="L"):
    z=unrect(v["J"])
    return z if gas is None else z/unrect(v[gas])

def ratio(row,gas="L"):
    a,b=row
    need(b["s"]==a["s"]+2 and b["t"]==a["t"],"shift")
    return normrow(b,gas)/normrow(a,gas)

def reflection(pair):
    left,right=map(unrect,pair)
    return [k for k,u in enumerate([right,-right,right.conjugate(),-right.conjugate()]) if u.overlaps(left)]

def fit(packet):
    data=packet["data"]
    need([v["t"] for v in data[::2]]==[-8,0,8] and all(v["s"]==17 for v in data[::2]),"nodes")
    l,m,r=[ratio(data[i:i+2]) for i in range(0,6,2)]
    need(l.overlaps(r.conjugate()) and m.imag.contains(0),"real law")
    x=r.real.intersection(l.real)
    y=r.imag.intersection(-l.imag)
    curvature=(m.real-x)/64
    need(curvature>0,"affine fit not excluded")
    slope=y/8
    shift=slope/(2*curvature)-17
    root=shift.unique_fmpz()
    need(root is not None and root>=0,"no unique nonnegative integer center")
    # Condition on the integer hypothesis, without fixing the scale.
    u=int(root)
    c=curvature.intersection(slope/(2*(17+u)))
    d=(m.real/c-(17+u)**2).intersection(x/c-(17+u)**2+64)
    need(d>0,"root pair")
    expected=(2*c*(19+u)*(-4))
    return dict(degree=2,curvature=box(curvature),shift=box(shift),h=u,scale=box(c),
                radius=box(d.sqrt()),imag=box(expected),mirror=reflection(packet["pair"]))

def model(c,h,r,z):
    return c*((z+h)**2+r*r)

def one(c,h,r,z):
    # Specific candidate solution, only after the shift polynomial has been inferred.
    q=2*c.sqrt()
    for eps in [-1,1]:
        a=(z+h+acb(0,eps*r))/2
        q*=((a+acb(1)/2).gamma()/a.gamma())
    return q

def predict(fit,packet):
    h=fit["h"]
    c=unpack(fit["scale"])
    b=ratio(packet["data"])
    need(packet["data"][0]["s"]==19 and packet["data"][0]["t"]==-4,"probe")
    d=b.real/c-(19+h)**2+16
    need(d>0,"transfer radius")
    radii=[unpack(fit["radius"]),d.sqrt()]
    obs=[]
    for i,(x,t) in enumerate([(17,0),(19,-4)]):
        r=radii[i]
        tests=[[(18,5)],[(15,7),(20,-11)]][i]
        values=[rect(model(c,h,r,acb(s,u))) for s,u in tests]
        a=one(c,h,r,acb(x,t))
        change=(-arb(2)/100*(arb.pi()*t).cosh()).exp()
        obs.append(dict(one=rect(a),double=values,periodic=rect(a*change)))
    return dict(transfer_imag=b.imag.overlaps(unpack(fit["imag"])),radius=box(radii[1]),pred=obs)

if __name__=="__main__":
    if sys.argv[1]=="fit":
        protect(["opening"],"fit")
        ans=fit(get("opening"))
        print(ans)
        record("fit",ans)
    elif sys.argv[1]=="predict":
        protect(["fit","transfer"],"forecast")
        ans=predict(get("fit"),get("transfer"))
        print(ans)
        record("forecast",ans)
    else:
        raise ValueError(sys.argv[1])
