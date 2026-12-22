"""Spatial reference pairs from a real modular form and its twists.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error learn.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a deleted local trace from calibrated wave returns
OFF-FRAME: theory with supplied Hecke recurrence, dilation and inversion grammar
"""
import json
from pathlib import Path
import sys
from flint import arb,acb,ctx


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


# Explicit only on the source side. Strings are indexed starting at zero.
masks = ("0+-","0+iI-","0+0-0-0+","0+--+","0+0-")
phases = {"0":acb(0),"+":acb(1),"-":acb(-1),"i":acb(0,1),"I":acb(0,-1)}


def twist(base,mask):
    q = len(mask)
    a = [(arb(j)/q,phases[c].conjugate()) for j,c in enumerate(mask) if c!="0"]
    norm = sum(v*acb(2*x).exp_pi_i() for x,v in a)
    require(abs(norm)>1,"Gauss sum")
    return lambda z:sum(v*base(z+x) for x,v in a)/norm


def tick(v):
    t = v*10**80
    n = int((t+arb(1)/2).floor().unique_fmpz())
    require(abs(t-n)<1,"calibration width")
    return n


def sample(f):
    out = []
    for j in range(64):
        v = f(acb(arb(j)/64,arb(1)/2))
        out.append([tick(v.real),tick(v.imag)])
    return out


def run():
    ctx.prec,ctx.threads = 512,1
    base = lambda z:z.modular_delta()
    return dict(reference=sample(base),records=[sample(twist(base,m)) for m in masks])


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = run()
    if sys.argv[1:]:
        require(data==json.loads(Path("grid.json").read_bytes()),"grid drift")
        print("Reference wave and five anonymous records reproduced")
    else:
        with Path("grid.json").open("x") as out:
            print(json.dumps(data,separators=(",",":")),file=out)
