"""Replay the initial incorrectly phased construction as a negative control.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access
"""
from hashlib import sha256
import sys,json
from source import world,ctx
from observe import need,read,observe


def digest(v):
    return sha256((json.dumps(v,separators=(",",":"))+"\n").encode()).hexdigest()


if __name__=="__main__":
    need(sys.argv[1:]==["--check"],"check only")
    ctx.prec=224
    keys=read("key")
    packets=[world(*row,wrong=True) for row in keys]
    ctx.prec=192
    for i,pin in enumerate(("34ab2fc72c017d8c5c28524d8b1e333a4847c4f1777c1b734592dbb7827856f2",
                            "7b49900a42693ca96578f74591bfe172f3e3a5fa8849d949c69d3122827cfa56")):
        signals=[v[i][:3] for v in packets]
        need(digest(signals)==pin,"original tape")
        laws=[observe(3+2*i,v) for v in signals]
        need(not any(t["first"] or t["repeat"] for t in laws),"bad phase passed")
        need(digest(laws)=="d8f55e56c7a33481b7fef1be2787c2478105e6b0169b527fbfa160486d74bd6c","result")
    print("replayed original negative control")
