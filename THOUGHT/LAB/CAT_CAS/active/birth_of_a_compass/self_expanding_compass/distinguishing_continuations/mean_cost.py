"""Post-score bound on total purchases, conditional on the response catalogue.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import json

from run import PINS

ROOT = Path(__file__).resolve().parent


def read(name):
    raw = (ROOT/name).read_bytes()
    if sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError("Unexpected input")
    return json.loads(raw)


def lower(n):
    # Relax spatial constraints entirely. Costs count both orientations.
    # Following a zero reply leaves a smaller, fully paired problem.
    # A sole exclusive hit resolves one world. Two exclusive hits
    # leave two distinguishable branches each containing two choices.
    # A joint reply on k worlds leaves a fresh paired problem of size k.
    # Discard constant queries. Each recursive argument strictly shrinks.
    best = [0]
    for size in range(1,n+1):
        choices = [best[size-1]]
        if size>=2:
            choices.append(4+best[size-2])
        for k in range(1,min(size,4)):
            choices.append(best[k]+best[size-k])
        best.append(2*size+min(choices))
    return best


def same_partition(a,b):
    def projection(policy):
        return [(node["family"],node.get("next")) for node in policy["nodes"]]
    return projection(a)==projection(b)


def main():
    records = read("scores.json")["records"]
    blocks = read("trees.holo")["geometry"]["coordinates"]["data"]["blocks"]
    for block in blocks:
        r = block["rank"]
        n = 4**r
        floor = lower(n)[-1]
        plans = block["plans"]
        rows = [x for x in records if x["rank"]==r]
        if len(rows)!=4 or any(row["results"][a]["paid"]!=floor or
                               row["results"][a]["passed"]!=n for row in rows
                               for a in ("active","minimax")):
            raise ValueError("Relaxation gap")
        if not same_partition(plans["active"],plans["minimax"]):
            raise ValueError("Different branches")
        print("rank",r,"signed cost",floor,"mean",floor/(2*n),"identical splits")


if __name__=="__main__":
    main()
