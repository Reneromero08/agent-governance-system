"""Three-mask test. No amplitudes or key in third-mask selection except phase labels.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: challenge rival primitive bases before paying for another observation
OFF-FRAME: scalar reflection bound, three character options, level-one eigenform and arbitrary reflected copies
"""
import sys,json
from pathlib import Path
from functools import cache
from hashlib import sha256
from flint import ctx,arb,acb,arb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"blind_reflection"))
import reader
from observe import guard,read,save,height,need
ctx.prec=224


def decode(tape):
    alive=reader.LAWS
    log=[]
    for p,packet in tape:
        z=reader.label(p,tuple(map(tuple,packet)))
        if z is not None:
            alive=[t for t in alive if not t[1]%p or t==z]
        log.append([p,z,len(alive)])
    if len(tape)==2:
        nxt=next((p for p in (3,5,7,11) if all(d%p for _,d in alive)),None)
        return dict(ask=nxt,log=log)
    return dict(law=alive[0] if len(alive)==1 else None,log=log)


if __name__=="__main__":
    guard([],"unused")
    print(json.dumps([decode(t) for t in json.load(sys.stdin)]))
