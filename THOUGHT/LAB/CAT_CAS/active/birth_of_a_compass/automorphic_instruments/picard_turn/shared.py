"""Protocol, serialized balls and file guards.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise
"""
from pathlib import Path
import sys
from math import factorial,isqrt
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import need,load,save,guard,ctx
from flint import arb as R, acb as C
ctx.prec=416
ctx.threads=1
pi=R.pi()
center=R("64.45547594040859")
radius=R("1e-10")
offset=R(9)/2
freq=[R(0),R(12)]+[center+R(i)/2 for i in (-2,-1,0,1,2)]
hs=[4,8]
def encode(z):
    need(z.is_finite(),"finite")
    return [z.real.str(35),z.imag.str(35)]
def decode(row):
    return C(*map(R,row))
def ball(r):
    return R(0,R(r).upper())
def inflate(x,e):
    return x+C(ball(e),ball(e))
def chart(name,field="rows"):
    record=load(name)
    need(record["center"]=="64.45547594040859","spectrum")
    return {(a,b):R(l).union(R(u))/record["scale"] for a,b,l,u in record[field]}
