"""Small blind labels by assigning all clock outputs with collision pruning.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
from itertools import combinations_with_replacement
from functools import lru_cache
from random import Random


@lru_cache(None)
def conflict(q,d):
    return {(r*d)%q for r in range(q)}


def witness(g):
    # Fix output origin. At each level try all remaining symbols. There
    # is no bin, prime, exponent or multiscale assumption in this oracle.
    q = len(g)
    if any(len(conflict(q,g[i]-g[j]))==q for i in range(q) for j in range(i)):
        return None
    out = [0]
    def visit():
        i = len(out)
        if i==q:
            return out.copy()
        for z in range(q):
            if all((z-y)%q not in conflict(q,g[j]-g[i]) for j,y in enumerate(out)):
                out.append(z)
                found = visit()
                if found:
                    return found
                out.pop()
        return None
    return visit()


def examples():
    rng = Random(718193)
    rows = []
    for p,e in [(2,1),(3,1),(2,2),(2,3),(3,2)]:
        q = p**e
        for h in combinations_with_replacement(range(q),q):
            # Keep all positives and draw one in forty negatives. No
            # example contains a target program or a layout witness.
            good = bool(witness(h))
            if good or rng.randrange(40)==0:
                g = list(h)
                rng.shuffle(g)
                rows.append((p,e,g,int(good)))
    return rows
