"""Transfer the same real-coordinate switch from the weak branch to the other three.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds
"""
from pathlib import Path
import sys,json
from flint import arb as R,ctx
ctx.prec=200
def must(ok,msg):
    if not ok:
        raise ValueError(msg)
def apply(sigma):
    # Public-coordinate only, with either choice safe in the small undecided overlap.
    if sigma<=9:
        return 17
    x=(R(5)/13)**((sigma-9)/2)
    if 25*x>=23:
        return 17
    if 25*x<=23:
        return 13
    must(x>R(".9199") and x<R(".921"),"comparison precision")
    return 17
def lead(r):
    return abs(R(r["lead"]))
def leftover(r):
    return lead(r)-R(r["gap"])
def transfer(rows):
    out=[]
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        must(a["center"]==b["center"] and (a["h"],b["h"])==(4,8),"orders")
        if a["center"]=="64.64224840134801":
            continue
        must(max(lead(a)+leftover(a),lead(b)+leftover(b))<R(".25"),"principal")
        for mode,r in [(17,R(322)/289),(13,-R(238)/169)]:
            t=(abs(-R(14)/25-r)*lead(a)-leftover(b)-abs(r)*leftover(a))/(1+abs(r))
            margin=t*R(5)**(R(9)/4)
            print(a["center"],mode,margin.str(7))
            out.append(dict(center=a["center"],mode=mode,scaled=margin.str(20),
                            passed=bool(margin>R(".001"))))
    return out
s=9+2*(R(23)/25).log()/(R(5)/13).log()
must(apply(R(9))==17 and apply(s-R(".0001"))==17 and apply(s+R(".0001"))==13,"switch")
must(3980*9199-3560*10000>100*10000 and 1535*1000-1555*921>100*1000,"overlap")
print("switch",s.str(16))
records=json.loads(Path("../picard_turn/cross.json").read_text())
out=dict(threshold=s.str(20),bounds=transfer(records["rows"]))
f=Path("switch.json")
if "--check" in sys.argv:
    must(out==json.loads(f.read_text()),"drift")
else:
    with f.open("x") as t:
        t.write(json.dumps(out,indent=1)+"\n")
