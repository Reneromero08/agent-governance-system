"""Infer an invertible relation on anonymous disagreement counts.

FRAME: bridge
CONSTRUCTION INPUTS: binary words, error credits, small linear forms and a discrepancy ranker
VERIFICATION INPUTS: held-out words, literal replay and proof of the fitted relation
CARRIER: catalytic_tape
REPRO: python -B run_loan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer redundant paid information and reuse it during search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured history, fixed noise limit and supplied residual coding language
"""
from random import Random
from itertools import product
from evidence import check,ident


def fit():
    rng = Random(293717014)
    cases = []
    for _ in range(96):
        length = rng.randrange(3,19)
        observed = rng.randrange(1<<length)
        def noisy():
            return observed^sum(1<<i for i in rng.sample(range(length),rng.randrange(3)))
        a,b = noisy(),noisy()
        # The trainer can see a synthetic history and label how many
        # anchor errors fall in the disagreement. At readout only the
        # first three features remain available.
        cases.append(((a^b).bit_count(),(a^observed).bit_count(),
                      (b^observed).bit_count(),((a^b)&(a^observed)).bit_count()))
    candidates = []
    rejected = []
    for p in product(range(-2,3),range(-2,3),range(-2,3),range(-2,3),range(1,4)):
        u,v,w,bias,scale = p
        for i,(a,b,c,t) in enumerate(cases):
            if u*a+v*b+w*c+bias!=t*scale:
                rejected.append((p,i))
                break
        else:
            candidates.append(p)
    check(len(candidates)==1,'Underdetermined model')
    code = [i+2 for i in candidates[0][:4]]+[candidates[0][4]]
    return code,dict(cases=cases,excluded=ident(rejected),count=len(rejected))


def infer(code,distance,first,second):
    a,b,c,d = (x-2 for x in code[:4])
    answer,rem = divmod(a*distance+b*first+c*second+d,code[4])
    check(not rem and 0<=answer<=first,'Inconsistent observations')
    return answer
