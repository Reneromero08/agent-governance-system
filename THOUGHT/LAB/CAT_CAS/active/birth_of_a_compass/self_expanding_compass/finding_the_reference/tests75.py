"""Analytical traps and independent pilot. No main cases.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register
"""
from itertools import combinations
from panels75 import practice
from construct75 import construct,receiver
from reader75 import groups,incidences
from score75 import score


def test():
    with receiver() as send:
        fitted = send("fit",*practice())
        rule = fitted["words"]
        assert rule==[5,3,2,1]
        program = [1,-1,1,2,2]
        for case in [(2,3,4,False,"mixed",1),(3,2,7,True,"unit",2),
                     (2,3,6,False,"blind",0),(2,6,96,False,"scale",0)]:
            record = construct(case,7507,program,rule,send)
            detail = score(record,7507,program)
            print(case, [p["ok"] for p in detail["plans"]])
    total = 0
    for q in range(2,13):
        for d in range(q):
            base = [(i,(i+d)%q) for i in range(q)]
            for h in range(q):
                for other in range(q):
                    obs = base+[(h,(h+other)%q)]
                    assert (groups(q,obs,rule[0])==[[0,1]])==(d==other)
                    total += 1
    # Missing a whole motif, two possible populations agree on all
    # observations. Even a complete sweep of the first cannot help.
    prefix = [(i,i) for i in range(3)]
    assert groups(3,prefix,5)==groups(3,prefix+[(2,2)],5)
    assert groups(3,prefix,5)!=groups(3,prefix+[(2,1)],5)
    # Four co-moving sites split after one corrupt calibration entry.
    intact = [(j,j,j,j) for j in range(3)]+[(1,1,1,1)]
    assert groups(3,intact,5)==[[0,1,2,3]]
    assert groups(3,intact[:-1]+[(1,1,1,0)],5)==[[0,1,2],[3]]
    # A duplicated column cannot certify a change of those two sites.
    weak = incidences(6,2,0)
    assert any(all((i in t)==(j in t) for t in weak) for i,j in combinations(range(6),2))
    for n in range(4,1300):
        triples = incidences(n,2,1)
        assert len(triples)==(2*n+2)//3
        assert all(2<=len(x)<=3 for x in triples)
    print("physical gap checks",total,"layouts",1296)


if __name__=="__main__":
    test()
