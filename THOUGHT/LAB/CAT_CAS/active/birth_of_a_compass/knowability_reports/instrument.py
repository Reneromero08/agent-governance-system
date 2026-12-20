"""Compile an anonymous binary experiment. No environment or verifier imports.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_invention.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a two-query instrument from anonymous row utilities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite decision theory, external clock and atomic queries
"""
from itertools import product
from math import gcd


def calibrate(rows):
    """rows[i][y][t] is the number of prior observations with late y, label t."""
    n = len(rows)
    size = len(rows[0])
    groups = {}
    for y in range(size):
        diff = tuple(row[y][1]-row[y][0] for row in rows)
        scale = gcd(*diff) or 1
        sign = next((1 if d>0 else -1 for d in diff if d),1)
        key = tuple(sign*d//scale for d in diff)
        groups.setdefault(key,[]).append((y,sign<0))

    # For any partition an optimal decoder exists that agrees up to sign
    # on proportional payoff contrasts. Equal replies are allowed.
    catalogue = {}
    for choices in product(range(4),repeat=len(groups)):
        decoder = [None]*size
        for code,members in zip(choices,groups.values()):
            for y,invert in members:
                decoder[y] = (int(invert)^(code>>1),int(invert)^(code&1))
        utility = [[sum(pair[pick[b]] for pair,pick in zip(row,decoder))
                    for b in (0,1)] for row in rows]
        delta = tuple(one-zero for zero,one in utility)
        if delta < tuple(-d for d in delta):
            continue  # swapping both messages leaves the attainable scores unchanged
        base = sum(zero for zero,_ in utility)
        if delta not in catalogue or base>catalogue[delta][0]:
            catalogue[delta] = base,tuple(decoder)
    # Subset sums are a small-domain cache, never consulted by deployed code.
    bank = []
    for delta,(base,decoder) in catalogue.items():
        sums = [0]
        for d in delta:
            sums += [v+d for v in sums]
        bank.append((base,decoder,sums))
    return n,bank


def invent(model,columns):
    """Return optimum, full-access bound, optimal fixed-pair score and program."""
    n,bank = model
    mask = (1<<n)-1
    if not columns or any(c<0 or c>mask for c in columns):
        raise ValueError('Need at least one legal binary column')
    best = fixed = ceiling = -1
    for base,decoder,u in bank:
        ceiling = max(ceiling,base+sum(max(0,u[1<<i]) for i in range(n)))
        for root,c in enumerate(columns):
            arms = []
            for side in (mask^c,c):
                options = []
                for j,q in enumerate(columns):
                    x = u[side&q]
                    z = u[side]-x
                    options.append((max(0,x)+max(0,z),j,(int(z>0),int(x>0))))
                arms.append(options)
            fixed = max(fixed,base+max(l[0]+r[0] for l,r in zip(*arms)))
            l,r = [max(a) for a in arms]
            gain = base+l[0]+r[0]
            if gain>best:
                best = gain
                program = root,(l[1:],r[1:]),decoder
    return best,ceiling,fixed,program


def deploy(program,probe,late):
    """One mutable bit between calls. Late information arrives after retention."""
    root,arms,decoder = program
    bit = probe(root)
    bit = arms[bit][1][probe(arms[bit][0])]
    return decoder[late()][bit]
