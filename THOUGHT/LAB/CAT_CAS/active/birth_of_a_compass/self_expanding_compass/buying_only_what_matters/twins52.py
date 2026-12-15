"""Adversarial pairs and extremal agreements, adapted from OpenCode Go Flash.

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from random import Random


def extrema(c,send):
    if not isinstance(c,(list,tuple)) or not callable(send):
        raise ValueError("bad interface")
    if any(type(v) is not int or v not in (-1,0,1) for v in c):
        raise ValueError("bad cell")
    rows = []
    for sign in (-1,1):
        r = send(tuple(x or sign for x in c))
        if type(r) is not tuple or not r or any(type(v) is not int or v not in (-1,1) for v in r):
            raise ValueError("bad reply")
        rows.append(r)
    low,high = rows
    if len(low)!=len(high):
        raise ValueError("inconsistent output width")
    uncertain = tuple(i for i,(a,b) in enumerate(zip(low,high,strict=True)) if a!=b)
    return (None,uncertain) if uncertain else (low,())


def make_pair(d,seed):
    """Generate a near double in the origin coordinates of the 4096-tick window."""
    if type(d) is not int or not 57<=d<=112 or type(seed) is not int:
        raise ValueError("bad pair")
    m = 2*d
    audit = {t%m for t in range(4063,4095)}
    target = {t%m for t in range(4096,4224)}
    feasible = [k for k in range(d,m) if k in target and k not in audit]
    if not feasible:
        raise ValueError("no exception")
    rng = Random(seed)
    a = [rng.randrange(2) for _ in range(d)]
    k = rng.choice(feasible)
    b = a+a
    b[k] ^= 1
    return a,b,k
