"""A codec for monotone functions of any four of eight variables.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
from itertools import combinations

# Order is public and fixed before running the school.
EDGES = ((2,3),(1,2),(0,3),(1,5),(0,2),(4,5),(1,3),(0,4))
BANK = tuple(combinations(range(len(EDGES)),4))


def antichains(start=0,terms=()):
    # Build only irredundant formulas. No enumeration of all 16-bit strings.
    yield terms
    for t in range(start,16):
        if all(old&t!=old for old in terms):
            yield from antichains(t+1,terms+(t,))


BOOK = tuple(antichains())


def compress(terms):
    variables = [i for i in range(8) if any(t>>i&1 for t in terms)]
    if len(variables)>4:
        raise ValueError("no space")
    i = next(i for i,b in enumerate(BANK) if set(variables)<=set(b))
    local = tuple(sorted(sum(((t>>v)&1)<<j for j,v in enumerate(BANK[i])) for t in terms))
    k = i*len(BOOK)+BOOK.index(local)
    if k>=1<<14 or expand(k)!=tuple(sorted(terms)):
        raise ValueError("bad codec")
    return k


def expand(k):
    if type(k)!=int or not 0<=k<len(BANK)*len(BOOK):
        raise ValueError("invalid program")
    i,j = divmod(k,len(BOOK))
    return tuple(sum(((t>>z)&1)<<v for z,v in enumerate(BANK[i])) for t in BOOK[j])


def fields(program):
    return tuple(tuple(EDGES[i] for i in range(8) if t>>i&1) for t in expand(program))


def compute(terms,bits):
    return any(bits&t==t for t in terms)
