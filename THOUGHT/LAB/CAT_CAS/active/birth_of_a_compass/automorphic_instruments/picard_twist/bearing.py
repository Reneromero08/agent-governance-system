"""Separate the remaining directions using a single signed spatial statistic.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct finite arithmetic from the location of spatial reflection and a selected Euler factor
OFF-FRAME: full Gaussian parent, prime quadratic twists trivial on units, height and prime access
"""
from reader import *

def sense(l):
    a,b=l
    x,y=1,0
    for _ in range(8):
        x,y=a*x+b*y,a*y-b*x
    return (y>0)-(y<0)

def answer(packet,bit):
    choices=candidates(packet)
    if len(choices)!=1:
        choices=[l for l in choices if sense(l)==bit]
    return choices[0] if len(choices)==1 else None

if __name__=="__main__":
    protect(["opening","bits"],"bearing")
    out=[answer(packet,bit) for packet,bit in zip(get("opening"),get("bits"),strict=True)]
    record("bearing",out)
    print("unique",sum(x is not None for x in out))
