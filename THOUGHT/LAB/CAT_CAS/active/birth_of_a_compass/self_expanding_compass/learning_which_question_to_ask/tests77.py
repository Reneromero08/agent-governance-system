"""Short controls for incidence, support fidelity and learned choices.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B run77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from itertools import product
from random import Random
import numpy as np
from ask77 import train,propose,execute
from banks77 import binary,intervals,training,encode
from grade77 import check,binary_test,witness


def controls():
    fit = train(training())
    assert fit["contradictions"]==0
    p = fit["program"]
    rng = Random(770043)
    total = 0
    for m in range(1,9):
        for f in range(4):
            for _ in range(3):
                words = [rng.randrange(1<<m) for i in range(8)]
                info = binary(words)
                plan = propose(encode(info,m,f),p)
                result = check(info,m,f,plan)
                assert result["valid"] and result["optimal"] and result["challenge"]
                assert result["used"]==result["min"]
                exact = binary_test(words,m,f,plan,lambda _,a,b:execute(a,b))
                assert exact["readings"]==exact["right"]
                # Independent balls, including errors on different settings.
                balls = [{x^k for k in range(1<<m) if k.bit_count()<=f} for x in words]
                for i,j in product(range(8),repeat=2):
                    assert bool(balls[i]&balls[j])==(int(info[i,j]).bit_count()<=2*f)
                total += 1
    lo = np.array([[0,0],[1,2],[2,4]])
    hi = lo+1
    assert intervals(lo,hi).tolist()==[[0,2,3],[2,0,2],[3,2,0]]
    assert witness(lo,hi,1,0,2)==[0,4]
    # Transitive chains force stable answers to coincide, while a
    # particular outcome can still exclude one of the endpoints.
    path = intervals(lo[:,:1],hi[:,:1])
    q = propose(encode(path,1,0),p)
    assert q["question"]==[0,0,0] and q["keep"]==0
    assert 0 not in range(int(lo[2,0]),int(hi[2,0])+1)
    print("controls",total,"binary and two interval boundaries",fit)


if __name__=="__main__":
    controls()
