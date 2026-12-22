"""Post-test simple baseline with the family model known from the start.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
"""
from classes import *
def run():
    seen={}
    for (d,l,p),row in zip(get("key"),get("phases"),strict=True):
        if p==2:
            seen[d,l]=dec(row[0])
    need(len(seen)==6,"roster")
    need(all(phase(d,l,2).overlaps(x) for (d,l),x in seen.items()),"phase")
    gap=min(int((abs(x-y)*10**12).lower().floor().unique_fmpz())
            for x,y in combinations(seen.values(),2))
    need(gap>0,"separate")
    return dict(single_mask=2,known_waves=len(seen),min_e12=gap)
if __name__=="__main__":
    a=run()
    print(a)
    record("shortcut",a)
