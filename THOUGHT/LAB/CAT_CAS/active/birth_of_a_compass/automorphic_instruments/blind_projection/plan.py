"""Seal a plan per reflection class without reading a target or grader.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access
"""
import json
from pathlib import Path
import sys
from flint import ctx
from geometry import solve,price
from model import Q,CUT,need,candidates,disk


def plan():
    ctx.prec,ctx.threads = 768,1
    def guard(event,args):
        if event=="open" and isinstance(args[0],(str,bytes)):
            raise PermissionError(args[0])
    sys.addaudithook(guard)
    try:
        Path("results.json").read_bytes()
    except PermissionError:
        pass
    else:
        raise ValueError("guard")
    panels = []
    for d in range(3,9):
        pts,rows = candidates(d)
        for N in (1,16):
            centers,radii = zip(*(disk(d,N,w) for w in rows))
            radius = max(radii)
            scores,axis,tree = solve(centers)
            rotated = solve([(-y,x) for x,y in centers])
            need(scores==rotated[0],"rotation")
            prices = {key:price(a,radius,Q)
                      for key,a in zip(("fixed","active","complex"),scores)}
            panels.append(dict(weight=12*d,N=N,roots=pts,centers=centers,
                               radius=radius,axis=axis,policy=tree,prices=prices))
    return json.dumps(dict(scale=Q,prime_cut=CUT,panels=panels),indent=1)+"\n"


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    if sys.argv[1:]:
        old = Path("trees.json").read_text()
        need(old==plan(),"plan drift")
        print("12 premeasurement trees reproduced")
    else:
        with Path("trees.json").open("x") as out:
            out.write(plan())
