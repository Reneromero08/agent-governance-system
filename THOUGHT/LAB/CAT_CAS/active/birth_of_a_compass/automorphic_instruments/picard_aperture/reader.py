"""Two-stage integer comparison. Reveal both challenges only after assigning.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains
"""
from base import *
def contains(bounds,x):
    return bounds[0]<=x<=bounds[1]
def run():
    if sys.argv[1]=="call":
        protect(["templates","first"],"calls")
        templates=get("templates")
        calls=[]
        for x in get("first"):
            matches=[t[:2] for t in templates if contains(t[2],x)]
            need(len(matches)==1,"unique")
            calls.append(matches[0])
        record("calls",calls)
    else:
        protect(["templates","calls","returns"],"decisions")
        tests={tuple(p[:2]):p[3:] for p in get("templates")}
        record("decisions",[[contains(a,b) for a,b in zip(tests[tuple(u)],z,strict=True)]
                            for u,z in zip(get("calls"),get("returns"),strict=True)])
if __name__=="__main__":
    run()
