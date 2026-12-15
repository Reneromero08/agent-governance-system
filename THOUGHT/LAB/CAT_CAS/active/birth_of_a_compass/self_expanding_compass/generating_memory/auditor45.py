"""Independent opportunity checks adapted from the two OpenCode Go Flash proposals.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B pair45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a measurement rule by simulating opposing answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""


def reach(visits,p):
    if type(p) is not int or p not in (-1,1):
        raise ValueError("polarity")
    counts = []
    for y in (-1,1):
        n = 0
        for q,arm in visits:
            if type(q) is not int or q<0 or type(arm) is not int or arm not in (16,17):
                raise ValueError("turn or action")
            n += {16:-1,17:1}[arm] == y*p**q
        counts.append(n)
    return tuple(counts)


def audit_seed(cycle,p,visits):
    if type(p) is not int or p not in (-1,1) or not cycle:
        raise ValueError("empty cycle or polarity")
    if any(type(x) is not int or x not in (-1,0,1) for x in cycle):
        raise ValueError("cycle")
    missing = {i:[] for i,x in enumerate(cycle) if x==0}
    last = -1
    for offset,arm in visits:
        if type(offset) is not int or offset<=last or type(arm) is not int or arm not in (16,17):
            raise ValueError("invalid action log")
        last = offset
        q,j = divmod(offset,len(cycle))
        if j in missing:
            missing[j].append((q,arm))
    return missing


def check():
    assert reach([],1)==(0,0)
    assert reach([(2,16),(2,16),(5,17)],-1)==(3,0)
    assert reach([(0,16),(3,16),(3,17),(8,17),(15,16)],-1)==(2,3)
    assert audit_seed([0,1,0],-1,[(0,16),(1,17),(2,16),(3,17),(4,16),(5,17),(6,16)])=={
        0:[(0,16),(1,17),(2,16)],2:[(0,16),(1,17)]}
    for v in ([(0,17),(0,17)],[(2,17),(1,17)],[(-1,17)],[(0,18)]):
        try:
            audit_seed([0],1,v)
        except ValueError:
            continue
        raise AssertionError("bad action log")
    for p in (-1,1):
        for q in range(64):
            assert reach([(q,16),(q+1,17)],p)==((1,1) if p==1 else
                                                 ((0,2) if q%2 else (2,0)))


if __name__=="__main__":
    check()
