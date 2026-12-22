"""Withheld unitarily normalized a_131, in branches sorted by a_2.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access
"""
from hashlib import sha256
from pathlib import Path
import json
import sys
from flint import ctx,arb
import model
from model import need

SEAL = "9a471020b1d078ed4435e0705100a3d5719c520985b5e4716ac58c45e61969cf"


def sealed():
    data = Path("trees.json").read_bytes()
    need(sha256(data).hexdigest()==SEAL,"policy drift")
    return json.loads(data)


def run():
    ctx.prec,ctx.threads = 768,1
    plans = sealed()
    # Extend only this standalone process's coefficient basis, after sealing
    # the trees. The Euler predictor and planner are never called here.
    model.CUT,model.PRIMES = 131,[2,131]
    rows = []
    for panel in plans["panels"]:
        pts,alts = model.candidates(panel["weight"]//12)
        need(pts==panel["roots"],"label")
        values = []
        for row in alts:
            c = row[131]*(1 if panel["N"]==1 else -1)
            c /= arb(131)**(arb(panel["weight"]-1)/2)
            n = int((c*10**12).mid().floor().unique_fmpz())
            need(abs(c*10**12-n)<2,"precision")
            values.append(n)
        rows.append(values)
    return dict(scale=10**12,radius=2,rows=rows)


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = run()
    if sys.argv[1:]:
        need(data==json.loads(Path("held.json").read_bytes()),"prediction drift")
        print("Withheld predictions replayed")
    else:
        with Path("held.json").open("x") as out:
            print(json.dumps(data,indent=1),file=out)
