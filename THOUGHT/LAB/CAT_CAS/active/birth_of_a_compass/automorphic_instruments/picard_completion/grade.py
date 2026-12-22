"""Open checks after prediction. Never imported by the reader.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the completion shift from independent gas and unfolded spatial measurements
OFF-FRAME: full Gaussian inputs, fixed pure harmonic, certified cusp windows
"""
from infer import *

def grade():
    f,p=get("fit"),get("forecast")
    h,c=f["h"],unpack(f["scale"])
    truth=get("setting")
    actual=1/(2*arb.pi())**2
    radius=[unpack(f["radius"]),unpack(p["radius"])]
    out=dict(shift=truth["h"]==h,scale=c.contains(actual),transfer=p["transfer_imag"],
             mirror=f["mirror"],separated=not radius[0].overlaps(radius[1]),lines=[])
    start=[get("opening")["data"][2:4],get("transfer")["data"]]
    for i,row in enumerate(get("sealed")):
        reference=get(["../picard_clock/occupied","occupied"][i])["inclusion"]
        center=arb(reference["center"])+arb(0,arb("1e-10").upper())
        base=start[i][0]
        w=ratio(start[i])
        simple=ratio(start[i] if i else get("opening")["data"][4:6])
        first=base if i else get("opening")["data"][4]
        # If exact scale and quadratic form supplied, one complex quotient suffices.
        k=simple.imag/(2*actual*first["t"])-first["s"]
        r=(simple.real/actual-(first["s"]+k)**2+first["t"]**2).sqrt()
        observed=row["data"]
        u=normrow(observed[-1])/normrow(base)
        y=p["pred"][i]
        tests=[]
        for j,v in enumerate(y["double"]):
            pair=observed[2*j:2*j+2]
            s,t=pair[0]["s"],pair[0]["t"]
            need((s,t)==[[(18,5)],[(15,7),(20,-11)]][i][j],"arguments")
            z=ratio(pair)
            candidate=unrect(v)
            tests.append(dict(arg=[s,t],observed=rect(z),fit=candidate.overlaps(z),
                conjugate=candidate.overlaps(z.conjugate()),unit=candidate.overlaps(ratio(pair,None)),
                wrong_orientation=candidate.overlaps(ratio(pair,"reverse")),
                other_spectrum=model(c,h,radius[1-i],acb(s,t)).overlaps(z)))
        need(observed[-1]["s"]==base["s"]+1 and observed[-1]["t"]==base["t"],"one")
        out["lines"].append(dict(radius=radius[i].contains(center),direct_h=box(k),direct_r=box(r),
            direct_ok=k.contains(h) and r.contains(center),one=rect(u),
            gamma=u.overlaps(unrect(y["one"])),periodic=u.overlaps(unrect(y["periodic"])),
            points=tests,mirror=reflection(row["pair"]) if i else f["mirror"]))
    return out

if __name__=="__main__":
    out=grade()
    print(out)
    record("grade",out)
