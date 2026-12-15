"""Independent scalar expansion adapted from OpenCode Go Flash. For verification only.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid chronologies, reassembled words, erasures and synthetic interventions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run54.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how to schedule measurements before committing to a law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""


def reference(d,p,multipliers,observed,targets):
    candidates = [None]
    for m in multipliers:
        candidates.extend((m,r) for r in range(m*d))

    def sign(cand,t):
        phase = p**((t//d)%2)
        if cand is None:
            return phase
        m,r = cand
        return -phase if t%(d*m)==r else phase

    result = {}
    for index,cand in enumerate(candidates):
        known = [0]*d
        for t,x in observed:
            implied = x*sign(cand,t)
            if known[t%d] not in (0,implied):
                break
            known[t%d] = implied
        else:
            result[index] = tuple(known[t%d]*sign(cand,t) for t in targets)
    return result


def controls():
    assert reference(2,-1,(3,),((0,1),(4,1)),(1,2,8))=={
        0:(0,-1,1),2:(0,-1,1),3:(0,1,-1),4:(0,-1,1),6:(0,-1,1)}
    # Use a later target than the separating reading. A forecast cannot use the future.
    obs = [(0,1),(1,1)]
    assert reference(1,1,(3,),obs,[9])[0]==(1,)
    assert reference(1,-1,(3,),obs,[9])[2]==(-1,)
    obs.append((5,-1))
    assert 0 not in reference(1,1,(3,),obs,[9])
    assert reference(1,-1,(3,),obs,[9])[2]==(-1,)
