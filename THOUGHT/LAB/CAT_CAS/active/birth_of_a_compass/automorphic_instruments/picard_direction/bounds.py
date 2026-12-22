"""Uniform analytical checks for translated grids and dropped shifts.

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
def check():
    B=6*2**8*arb(10**46)
    need(2*pi*(arb(3)/5).cos()>arb("4.8") and
        (arb(3)/2)**8*(-arb("4.8")).exp()<arb(".5"),"strip")
    upper=2*B*24/arb("4.8")**5
    norm=4*upper*arb("1.35").exp()
    alias=2*norm/((2*pi*56*3/5).exp()-1)
    need(arb(4).exp()>54,"height")
    peak=B*54**5*arb(-324).exp()
    need(arb(2).sqrt()**5*(-6*54*(arb(2).sqrt()-1)).exp()<arb(".01"),"series")
    end=8*peak/(6*54-5)
    need(alias+end<arb("1e-20") and 10**6*peak<arb("1e-45"),"budget")
    return dict(alias_e55=ceil(alias*10**55),end_e100=ceil(end*10**100),
                high_peak_e100=ceil(peak*10**100))
if __name__=="__main__":
    out=check()
    record("bounds",out)
    print(out)
