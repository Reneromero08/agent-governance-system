"""Find a least observed complete clock. Adapted from OpenCode Go DeepSeek Flash.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from itertools import product
from random import Random


def worst(choices,limit=56):
    """One minimizer per slot. This uses hypothetical offers, never world replies."""
    if limit<1 or any(t<0 or a not in (16,17) for t,a in choices):
        raise ValueError("invalid calendar")
    best = None
    for d in range(1,limit+1):
        for p in (-1,1):
            minus = [0]*d
            plus = [0]*d
            for t,a in choices:
                target = 2*a-33
                if p==-1 and (t//d)&1:
                    target = -target
                (minus if target<0 else plus)[t%d] += 1
            cells = []
            matches = 0
            for m,q in zip(minus,plus,strict=True):
                cells.append(-1 if m<=q else 1)
                matches += min(m,q)
            candidate = matches,d,p,cells
            if best is None or candidate<best:
                best = candidate
    return best


def brute(choices,limit):
    return min((sum(c[t%d]*p**(t//d)==2*a-33 for t,a in choices),d,p,list(c))
               for d in range(1,limit+1) for p in (-1,1)
               for c in product((-1,1),repeat=d))


def test():
    rng = Random(48111)
    trials = 0
    for n in range(8):
        for s in product((16,17),repeat=n):
            for ts in (list(range(n)),sorted(rng.sample(range(224),n))):
                rows = list(zip(ts,s,strict=True))
                if worst(rows,5)!=brute(rows,5):
                    raise ValueError("disagreement with exhaustive minimizer")
                trials += 1
    print("calendars",trials,"alternation",worst([(t,16+t%2) for t in range(223)]))


if __name__=="__main__":
    test()
