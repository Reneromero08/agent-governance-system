"""New spatial integrals using the original projection. No calibration import.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the hidden geometry of an anonymous Picard experiment and test its arithmetic
OFF-FRAME: one occupied branch, synchronized anonymous sites, projective angles, recurrence and separate prime calibration
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../picard_faces").resolve()))
import spatial_run as base
from spatial_run import s,arb,get,record,unrect,need


def sites():
    return [arb(t) for t in (".83","3.77","-6.21")]


def audit(event,args):
    if event=="open" and str(args[0]) not in {
        "../picard_transport/odd.json","../picard_pair/even.json","fresh.json"}:
        raise PermissionError(str(args[0]))


if __name__=="__main__":
    need(Path("forecast.sha256").exists(),"forecast missing")
    sys.addaudithook(audit)
    base.sampling=sites
    base.bound()
    s.integrate=base.integrate
    radial=s.kernel(arb(get(s.source.files[0][0])["center"]))
    group=s.groups(0)
    rows=[]
    for a in base.PRIMES:
        f,g,h=s.panel(a,radial,group)
        if not rows:
            rows.append(f)
        else:
            need(all(unrect(x).overlaps(unrect(y)) for x,y in zip(rows[0],f,strict=True)),"full")
        rows.extend([g,h])
        print(a,"completed",flush=True)
    record("fresh",rows)
