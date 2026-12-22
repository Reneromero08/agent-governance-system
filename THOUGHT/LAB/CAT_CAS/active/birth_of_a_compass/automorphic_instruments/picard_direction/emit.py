"""Disclose an unoriented direction cone. No absolute phase sign or amplitude.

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
def line(x):
    v=unrect(x)
    if v.contains(0):
        return None
    u=v.mid()
    r=abs(u)
    if u.real<0 or (u.real==0 and u.imag<0):
        r=-r
    return rect(v/r)
def send(which):
    protect(["order"]+["moments"+str(j) for j in range(8)],which)
    many=[get("moments"+str(j)) for j in range(8)]
    record(which,[[line(v) for v in many[j][i][which]] for i,j in get("order")])
if __name__=="__main__":
    send(sys.argv[1])
