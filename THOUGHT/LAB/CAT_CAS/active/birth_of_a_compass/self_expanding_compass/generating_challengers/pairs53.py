"""Challenge pairs adapted from an OpenCode Go Flash proposal.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from random import Random
from clock53 import check


def paired(d,m,p,seed):
    """Only for independent world construction, never called by training or deployment."""
    check(57<=d and 2<=m and d*m<=639 and p in (-1,1))
    width = d*m
    audit = {t%width for t in range(4063,4095)}
    choices = sorted({t%width for t in range(4096,4224)}-audit)
    check(choices)
    rng = Random(seed)
    base = tuple(rng.choice((-1,1)) for _ in range(d))
    long = [base[j]*p**b for b in range(m) for j in range(d)]
    r = rng.choice(choices)
    long[r] *= -1
    return base,tuple(long),r
