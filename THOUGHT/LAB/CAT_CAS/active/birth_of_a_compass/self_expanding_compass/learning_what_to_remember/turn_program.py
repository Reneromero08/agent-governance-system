"""Expand an inherited cyclic subgroup by feedback without visiting its members.

FRAME: bridge
CONSTRUCTION INPUTS: ordered word sizes, one inherited move and a yes or no invariance interface
VERIFICATION INPUTS: literal finite orbits, independent arithmetic, shifts on actual sampled choices
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from evidence import check


def add(pair,move,moduli,times=1):
    return tuple((a+times*d)%m for a,d,m in zip(pair,move,moduli,strict=True))


def order(pair,moduli):
    # All moduli are powers of two. Orders in the two factors are nested.
    from math import gcd
    return max(m//gcd(x,m) for x,m in zip(pair,moduli,strict=True))


def contains(big,small,moduli):
    # Solve the multiple in the component of highest order, then test the pair.
    from math import gcd
    k = order(big,moduli)
    if k==1:
        return not any(small)
    for x,y,m in zip(big,small,moduli,strict=True):
        g = gcd(x,m)
        if m//g==k:
            if y%g:
                return False
            t = (y//g)*pow(x//g,-1,k)%k
            return add((0,0),big,moduli,t)==small
    raise ValueError('Non-binary modulus')


def offers(code,current,start,moduli):
    check(0<=code<64,'Unknown instruction')
    def edit(op,x,m):
        return (x,0,x+x,x//2)[op]%m
    candidate = tuple(edit((code>>(2*i))&3,x,m)
                      for i,(x,m) in enumerate(zip(current,moduli,strict=True)))
    yield candidate
    patch = tuple(x if code>>(4+i)&1 else 0 for i,x in enumerate(start))
    if any(patch):
        yield add(candidate,patch,moduli)


def grow(program,moduli,start,valid):
    check(len(moduli)==len(start)==2 and all(m>1 and m&(m-1)==0 for m in moduli)
          and start==add((0,0),start,moduli),'Wrong registers')
    current = start
    calls = 0
    turns = []
    while True:
        log = []
        before = order(current,moduli)
        for move in offers(program[0],current,start,moduli):
            if order(move,moduli)<=before:
                verdict = 'small'
            elif not contains(move,current,moduli):
                verdict = 'forget'
            else:
                calls += 1
                verdict = 'grow' if valid(move) else 'visible'
            log.append([list(move),verdict])
            if verdict=='grow':
                current = move
                break
        turns.append([before,log])
        if order(current,moduli)==before:
            return dict(size=before,generator=list(current),calls=calls,trace=turns)


def initial(reader,table,width):
    from joint_changes import refine,directions
    found = refine(table.n,reader[35],reader[34],table.group,table.point,table.challenge)
    shifts = list(directions(found['rows'],(1<<table.n)-1))
    mask = (1<<width)-1
    pairs = [(g&mask,g>>width) for g in shifts if g&mask and g>>width]
    return (pairs[0] if pairs else None),found
