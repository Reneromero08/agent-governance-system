"""Test both preregistered claims, charging failed attempts and paired follow-up jobs.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from random import Random
from worlds43 import BAGS, PRIMARY, PREFIX, FUTURE
from books43 import require


def verdict(archive,r):
    """Uncertainty is across bags. A failed trial stays in the denominator."""
    delta = [sum(row[k]["learn"]["verified"]-row[k]["reset"]["verified"]
                 for k in PRIMARY) for row in r["rows"]]
    rng = Random(4337001)
    draws = sorted(sum(rng.choices(delta,k=BAGS)) for _ in range(2000))
    follow = r["follow"]
    def total(k):
        cell = follow["primary/"+k]
        return cell["prefix"]+cell["cost"]
    chance = follow["fair/learn"]["any_write"]
    best = r["comparisons"]["best"]
    costs = r["costs"]["primary"]
    scans = sum(bag[k]["trials"]["learn"]["work"].get("scan",0)
                for bag in archive for k in PRIMARY)
    require(sum(delta)==follow["primary/learn"]["verified"]-
            follow["primary/reset"]["verified"],"paired discovery counts")
    return dict(denominator=BAGS*len(PRIMARY),verified_delta=sum(delta),
                delta95=[draws[49],draws[1949]],prefix_jobs=BAGS*len(PRIMARY)*PREFIX,
                cold_jobs=BAGS*len(PRIMARY)*FUTURE,noise_any_write=chance,
                discovery=draws[49]>0 and total("learn")<=total("reset"),
                competitive=best["ppm"]>=50000 and best["lo"]>0 and 10*chance<=BAGS,
                two_unit_scan=costs["learn"]+scans,four_unit_scan=costs["learn"]+3*scans,
                complete_cost={name:total(name) for name in
                               ("learn","reset","raw","simple","forced","enabled")})
