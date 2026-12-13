"""Verify the strict window thresholds without changing any forecast.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh guard216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band216 import check, committed, finish, options, pins, require
from curve216 import SCALE, interval
from order212 import engine
from theory194 import proof

SRC = ("guard216.py", "EdgeGuard.lean", "EdgeWindow.lean", "curve216.py",
       "center216.py", "order212.py", "theory194.py", "verify188.py",
       "curve.json", "center.json", "proofs.json")


def classify(h):
    low, high = interval(h, SCALE)
    require(low == max(Q(0), (10*h-1)/11) and 9*high == 10*h+1, "Interval scale")
    vertex = low > h-1 and high < h+1
    midpoint = high-low < 2
    require(vertex == (h < 8) and midpoint == (10*h < 89), "Threshold")
    return dict(step=str(h), low=str(low), high=str(high), vertex=vertex, midpoint=midpoint)


def run(write):
    committed("proofs", "curve", "center")
    src = pins(*SRC)
    before = engine()
    require(check("proofs.json")["engine"] == before, "Different FormalGen engine")
    require(SCALE == Q(1,40), "Changed discrepancy premise")
    laws = proof("EdgeGuard", ("vertex", "midpoint", "anyCenter"))
    examples = [classify(h) for h in (Q(1,20), Q(1,10), Q(7999,1000), Q(8), Q(17,2), Q(89,10))]
    rows = []
    for w in check("center.json")["rows"]:
        z = classify(Q(w["h"]))
        require(z["midpoint"] == (not w["wide"]), "Historical window width")
        rows.append({**z, **{k:w[k] for k in ("band", "packet", "path", "end")}})
    counts = {k:sum(w[k] for w in rows) for k in ("vertex", "midpoint")}
    print(len(rows), counts, laws["status"])
    require(before == engine(), "FormalGen changed during proof")
    finish("guard.json", src, write, engine=before, laws=laws, examples=examples, rows=rows, counts=counts,
           scope="Unit step model only. Width coverage is conditional on the discrepancy, direction "
                 "and exact step geometry. No local fit or structural result follows from coverage.")


if __name__ == "__main__":
    run(options(__doc__).write)
