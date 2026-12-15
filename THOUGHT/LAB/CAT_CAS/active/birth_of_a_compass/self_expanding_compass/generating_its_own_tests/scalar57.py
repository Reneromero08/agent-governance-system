"""Independent signed-word oracle. Extended from the Flash scalar implementation.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""


def possible(events,d,p,targets,top=639):
    # Missing keys count separately per width. One date may pay for many.
    tape = [(t,x*(p if t%(2*d)>=d else 1)) for t,x in events]
    states,answers = [],[]
    for m in range(2,top//d+1):
        w = m*d
        seen = {}
        if not all(seen.setdefault(t%w,x)==x for t,x in tape):
            continue
        missing = len({u%w for u in targets}-set(seen))
        edits = 0
        for j in range(d):
            row = [seen[t] for t in range(j,w,d) if t in seen]
            edits += min(row.count(-1),row.count(1))
        states.append([m,edits,missing])
        answers.append([seen.get(t%w,0)*p**((t//d)%2) for t in targets])
    result = None
    if answers and 0 not in answers[0] and all(a==answers[0] for a in answers):
        result = answers[0]
    return states,answers,result


def direct_words(events,d,p,future,top):
    from itertools import product
    replies = set()
    total = 0
    for w in range(2*d,top+1,d):
        for row in product((-1,1),repeat=w):
            def sign(t):
                return row[t%w]*p**(t//d)
            if all(sign(t)==x for t,x in events):
                replies.add(tuple(map(sign,future)))
                total += 1
    return total,replies
