"""Generate one-sided tests from equal words without access to a test device.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B contrast76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reader76 import row,responses


def available(width,laws):
    # None denotes the mandatory initial measurement. Empty denotes
    # a new setting with every port disabled.
    yield (None,((1,),(2,)))
    def extend(prefix,lo):
        yield prefix,responses(laws,row(width,prefix))
        if len(prefix)==3:
            return
        for i in range(lo,width):
            for j in (1,2,-1,-2):
                if not prefix or prefix[-1]!=(i,-j):
                    yield from extend(prefix+((i,j),),i)
    yield from extend((),0)


def cost(a):
    return len(a or ())


def invent(width,laws):
    # First collision with unequal predictions on the opposite source,
    # per bucket. Since generation is depth first, retain cheapest
    # representatives and order them by cost before pairing.
    lists = sorted(available(width,laws),key=lambda x:cost(x[0]))
    candidates = []
    for t in range(2):
        buckets = {}
        best = None
        for z,w in lists:
            j = w[t]
            if j not in buckets:
                buckets[j] = (z,w)
                continue
            a,b = buckets[j]
            if b[1-t]!=w[1-t]:
                candidate = (cost(a)+cost(z),a,z)
                if best is None or candidate[0]<best[0]:
                    best = candidate
        if not best:
            continue
        # First distinct settings of these same costs, with no use of
        # their predicted contrasts in choosing them.
        _,a,z = best
        h,f = next((m,x) for m,x in lists if cost(m)==cost(a))
        k,g = next((m,x) for m,x in lists if cost(m)==cost(z) and m!=h)
        candidates.append(dict(reject=t,settings=[a,z],control=[h,k],fixed=f[t]==g[t]))
    return dict(candidates=candidates,rows=len(lists))


if __name__=="__main__":
    print(json.dumps([invent(*pair) for pair in json.load(sys.stdin)]))
