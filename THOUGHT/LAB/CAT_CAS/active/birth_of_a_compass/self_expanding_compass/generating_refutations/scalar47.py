"""Reference set of possible readings for the independently reconstructed family.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
def possible(laws,t):
    outcomes = {}
    for law in laws:
        p,cells = law["p"],law["cycle"]
        j = t%len(cells)
        phase = p if (t-j)%(2*len(cells)) else 1
        for v in ((cells[j],) if cells[j] else (-1,1)):
            outcomes.setdefault(phase*v,(law,j,v))
    return outcomes


def witness(laws,t):
    pairs = possible(laws,t)
    if len(pairs)<2:
        return None
    def fill(row):
        law,j,v = row
        vals = [x or -1 for x in law["cycle"]]
        vals[j] = v
        return {"cycle":vals,"p":law["p"]}
    return fill(pairs[-1]),fill(pairs[1])


def certify(laws):
    signed = []
    for t in range(3680,3808):
        possible_here = possible(laws,t)
        if len(possible_here)!=1:
            return None
        signed.extend(possible_here)
    return tuple(signed)
