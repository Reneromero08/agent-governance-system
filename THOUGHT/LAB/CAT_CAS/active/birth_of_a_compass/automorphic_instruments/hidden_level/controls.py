"""Bind the corrected source to the original probes. Audit exact reader change.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar
"""
from units import *
def check():
    s=Path("read.py").read_text()
    fix=s.replace("f[degree-j]*arb(p)**(2*j-degree)","f[degree-j]*p**(2*j)").replace(
        "for j in range(len(Q))","for j in range(1,len(Q))")
    need(fix==Path("reader.py").read_text(),"reader drift")
    G=get("actual")
    need(len(G)==len(get("key"))==81,"cases")
    for r,s,q in zip(get("resolved"),get("scales"),get("queries"),strict=True):
        need(r["primitive"]==dict(s,trace=q["a"]),"choice transfer")
        need(q["js"]==[1,2] and q["fixed"]==q["det"],"fixed")
    # Verify actual scalar search returned zero, not a plurality of candidates.
    cons=set()
    from scale import factor
    for row in G:
        if str(row) in cons:
            continue
        cons.add(str(row))
        z,t=map(readball,row)
        for k in range(2,13,2):
            for b in range(1,1601):
                x=factor(k,b,0)*z
                if x.imag.contains(0) or x.real.contains(0):
                    y=factor(k,b,1)*t
                    need(not (x.imag.contains(0) and y.imag.contains(0)) and
                         not (x.real.contains(0) and y.real.contains(0)),"scalar passed")
    need(len(cons)==12,"cases")
    need(2*arb(1600).log()/4<2*pi,"alias")
    print("same choices, scalar controls excluded, alias bound holds")
if __name__=="__main__":
    check()
