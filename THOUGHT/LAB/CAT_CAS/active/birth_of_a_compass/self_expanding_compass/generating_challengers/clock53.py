"""Small independent reference routines adapted from the three OpenCode Go Flash proposals.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""


def check(ok):
    if not ok:
        raise ValueError("invalid recurrence")


def deletion(events,d,p):
    check(type(d) is int and 1<=d<=639 and type(p) is int and p in (-1,1))
    pos,neg = {},{}
    prev = -1
    for t,x in events:
        check(type(t) is int and prev<t<=4094 and type(x) is int and x in (-1,1))
        prev = t
        q,r = divmod(t,d)
        bucket = pos if x*(p if q&1 else 1)==1 else neg
        bucket.setdefault(r,[]).append(t)
    occupied = pos.keys()|neg.keys()
    minority = []
    for r in occupied:
        up,down = pos.get(r,[]),neg.get(r,[])
        minority.extend(down if len(up)>=len(down) else up)
    return len(occupied),sorted(minority)


def score(n,occupied,k):
    check(0<=occupied<=n and 0<=k<=n and n>0)
    return occupied+k*(1+(n-1).bit_length())


def check_union(laws,start=4096,stop=4224):
    for cells,p in laws:
        check(cells and type(p) is int and p in (-1,1)
              and all(type(x) is int and x in (-1,0,1) for x in cells))
    if not laws:
        return None
    forced = []
    for t in range(start,stop):
        agreed = None
        for cells,p in laws:
            q,r = divmod(t,len(cells))
            value = cells[r]*p**(q%2)
            if not value or (agreed is not None and value!=agreed):
                return None
            agreed = value
        forced.append(agreed)
    return tuple(forced)
