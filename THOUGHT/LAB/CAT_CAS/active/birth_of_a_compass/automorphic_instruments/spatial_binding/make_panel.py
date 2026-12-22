"""Prepare independent arm permutations. No identity linkage in the released data.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: choose a shared spatial measurement to challenge crossed gas records
OFF-FRAME: supplied copy model, local Hecke rule and coherent spatial projection
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import read,save,need,guard
from flint import ctx,arb,acb
from itertools import product
ctx.prec=192
check=sys.argv[1:]==["--check"]
need(check or not sys.argv[1:],"args")

from hashlib import sha256
from secrets import SystemRandom
import source
ctx.prec=224
need(sha256(Path("PLAN.md").read_bytes()).hexdigest()=="3b7a5ed39d5bcf6f9384ff9843deb21395cc1d5874f1e7bb549c1457b1919592","plan")
old=read("../two_masks/key")
lookup={tuple(row):i for i,row in enumerate(old)}
allowed=list(product((7,8,11),(1,3),(-1,0,1),(-1,0,1)))
need(sorted(lookup)==allowed,"old coverage")
fresh=list(product((19,),(2,4),(-1,0,1),(-1,0,1)))
rosters=[[[*z,z[2]*z[3]] for z in rows] for rows in (allowed,fresh)]
rosters[1].extend([[19,r,0,0,w] for r,w in product((2,4),(-1,1))])
rng=SystemRandom()
truth=read("truth") if check else []
packets=[]
for index,roster in enumerate(rosters):
    if not check:
        truth.append([rng.sample(roster,len(roster)) for _ in range(2)])
    arms=[]
    for j,p in enumerate((3,5)):
        rows=truth[index][j]
        need(sorted(rows)==sorted(roster),"key")
        if not index:
            clock=read("../two_masks/clock"+str(p))
            local=read("../two_masks/local"+str(p))
            arm=[clock[i]+local[i] for i in (lookup[tuple(z[:4])] for z in rows)]
        else:
            # Both masks erase the joint term, including the pure 15 copies.
            arm=[source.world(*row[:4])[j][:5] for row in rows]
        arms.append(arm)
    packets.append(arms)
save("truth",truth,check)
save("packets",packets,check)
print("sealed",list(map(len,rosters)),sha256(Path("packets.json").read_bytes()).hexdigest())
