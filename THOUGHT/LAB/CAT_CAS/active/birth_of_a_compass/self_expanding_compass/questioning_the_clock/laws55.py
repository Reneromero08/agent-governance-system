"""Derive acquisition alternatives from learned ratios. Score remaining assignments exactly.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run55.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to reconsider an inherited rule and compress competing explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from sparse55 import Local


def require(ok):
    if not ok:
        raise ValueError("invalid proposal")


def restore(events,d,p,ms,work):
    law = Local(d,p,tuple(m for m in ms if m*d<=639),work)
    for t,x in events:
        if not law.add(t,x):
            return None
    return law


def mass(law):
    # Probability of the paid signs if the calendar is fixed. Condition on
    # the supplied base width and give every placement equal prior weight.
    # Each live placement leaves an arbitrary sign in every unoccupied cell.
    return law.alive,law.capacity<<law.occupied


def compare(new,old,margin,work):
    a,b = new
    c,d = old
    work["rank"] += 7+4*(1+(b.bit_length()+d.bit_length()+margin)//64)
    return (a*d > (c*b)<<margin)-(a*d < (c*b)<<margin)


def encode(ratios,margin):
    require(0<=margin<=255 and 0<len(ratios)<=11)
    require(all(0<a<16 and 0<b<16 and a!=b for a,b in ratios))
    return [margin,*[16*a+b for a,b in ratios]]


def decode(program):
    margin,*entries = program
    ratios = tuple(divmod(k,16) for k in entries)
    require(len(set(ratios))==len(ratios) and encode(ratios,margin)==list(program))
    return ratios,margin


def proposals(d,p,ratios,work):
    for a,b in ratios:
        work["derive"] += 5
        n,r = divmod(a*d,b)
        if r or not 57<=n<=639:
            continue
        for s in (1,-1):
            # Same orientation at the common return. No access to the other signs.
            work["derive"] += 3
            if p**a==s**b:
                yield n,s


def select(events,anchor,ratios,margin,ms,work):
    original = mass(anchor)
    best = anchor
    for d,p in proposals(anchor.d,anchor.p,ratios,work):
        candidate = restore(events,d,p,ms,work)
        if candidate is None:
            continue
        weight = mass(candidate)
        if compare(weight,original,margin,work)<=0:
            continue
        order = compare(weight,mass(best),0,work)
        if order>0 or (order==0 and (d,-p)<(best.d,-best.p)):
            best = candidate
    return best
