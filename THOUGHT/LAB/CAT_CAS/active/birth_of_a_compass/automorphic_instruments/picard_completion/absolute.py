"""Post-score normalization test and same-scale control at the original width.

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
from field import source

def test():
    key=get("setting")
    h=key["h"]
    pi=arb.pi()
    result=[]
    for i,rows in enumerate([get("opening")["data"],get("transfer")["data"]]):
        r=arb(get(source.files[i][0])["center"])+arb(0,arb("1e-10").upper())
        val,two=source.energy(i)
        e,o=source.signal(val,two,h)
        for v in rows+get("sealed")[i]["data"]:
            s=acb(v["s"],v["t"])
            direct=sum(acb(e[m],o[m]*key["sign"][i])*(-s*arb(m).log()/2).exp() for m in e)
            err=arb(0,(arb(2).sqrt()*arb(22)**(5-v["s"])*2/(v["s"]-5)).upper())
            direct+=acb(err,err)
            gas=unrect(v["L"])
            need(direct.overlaps(gas),"Euler mismatch")
            M=(pi*r/2).exp()/(4*((s+h)*pi.log()).exp())
            for sign in [-1,1]:
                M*=((s+h+acb(0,sign*r))/2).gamma()
            J=unrect(v["J"])
            need((M*direct).overlaps(J) and (M*gas).overlaps(J),"Mellin mismatch")
            result.append([i,v["s"],v["t"],not (2*M*gas).overlaps(J)])
    a,b=get("sealed")
    def scale(row,gas):
        v=row[0]
        return ratio(row,gas).imag/(2*(v["s"]+get("fit")["h"])*v["t"])
    four=scale(a["data"][:2],"L")
    five=scale(b["data"][2:4],"L")
    flipped=scale(b["data"][2:4],"reverse")
    need(four.overlaps(five) and not four.overlaps(flipped),"joint scale")
    return dict(absolute=result,four=box(four),five=box(five),reverse=box(flipped))

if __name__=="__main__":
    ans=test()
    print(ans)
    record("absolute",ans)
