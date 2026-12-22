"""Separate grading path. Full allowed only after the phase predictions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: acquire masked critical directions by eliminating spatial reflection defects
OFF-FRAME: occupied Picard parents, common calibration, level one reflection, local Hecke recurrence
"""
from base import *
from spatial import series
import source
source.files.extend([("../picard_clock/odd","../picard_clock/fourth",2+1j)]+
    [("../picard_"+j+"/odd","../picard_"+j+"/even",2+1j) for j in
     ["completion","twist","registration"]])
def check(i):
    val,_=source.energy(i)
    def f(z):
        c,d=val(z)
        return c+d
    groups={m:sum((f(w)*acb(w.conjugate())**4 for w in source.reps(m)),acb(0))
            for m in range(1,485)}
    groups={n:w for n,w in groups.items() if not w.is_zero()}
    r=arb(get(source.files[i][0])["center"])
    pts=list(series(r,groups,[(arb(j)/60).exp() for j in range(241)]))
    need(pts[0].imag.contains(0),"reflection")
    full=[]
    for j in ticks:
        z=acb(0,arb(j)/240).exp()
        v=pts[0].real+2*sum((p*z**k).real for k,p in enumerate(pts[1:],1))
        full.append(v/60+ball("1e-20"))
    ideals_out=[]
    for a in ideals:
        trace=f(complex(*a))
        n=norm(a)
        values=[]
        for j,v in zip(ticks,full):
            q=phase(a)*acb(0,-arb(n).log()*j/8).exp()/arb(n).sqrt()
            values.append(rect(v*(1-trace*q+q*q)))
        ideals_out.append(dict(trace=box(trace),values=values))
    return dict(full=list(map(box,full)),records=ideals_out)
if __name__=="__main__":
    record("reference",[check(i) for i in range(7)])
