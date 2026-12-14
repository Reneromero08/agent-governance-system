"""Exact Boolean polynomial witnesses for shifts on a borrowed register.

FRAME: calibration
CONSTRUCTION INPUTS: arbitrary binary shift columns and a maximum degree
VERIFICATION INPUTS: all input/loan pairs by separate packed truth-table lookup
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from itertools import combinations
from hashlib import sha256
from relations import need


def subsets(n,d):
    return [sum(1<<i for i in row) for k in range(d+1) for row in combinations(range(n),k)]


def evaluate(cols,x):
    result = 0
    while x:
        u = x & -x
        result ^= cols[u.bit_length()-1]
        x ^= u
    return result


def solve(cols,m,s,degree):
    """Express the target as a sum of shifted readout monomials in the
    square-free Boolean ring. Failure only excludes the specified degree.
    """
    need(len(cols)==m*m and max(cols)<1<<s, "invalid columns")
    mon = subsets(s,degree)
    addr = {a:i for i,a in enumerate(sorted(subsets(m+s,degree)))}
    rows = [0]*len(addr)
    for j in range(m+1):
        block = ([0]*m+cols)[m*j:m*(j+1)]
        factors = [[1<<(m+k)] + [1<<i for i,x in enumerate(block) if x&(1<<k)]
                   for k in range(s)]
        polys = {0:{0}}
        for t,z in enumerate(mon):
            if z:
                b = z & -z
                # Multiplication uses X^2 = X. Duplicate terms cancel.
                new = set()
                for u in polys[z^b]:
                    for v in factors[b.bit_length()-1]:
                        uv = u | v
                        if uv in new:
                            new.remove(uv)
                        else:
                            new.add(uv)
                polys[z] = new
            cell = 1 << (j*len(mon)+t)
            for a in polys[z]:
                rows[addr[a]] ^= cell
    pivots = {}
    for i in reversed(range(len(rows))):
        row, b = rows[i], int(i==addr[(1<<m)-1])
        while row:
            j = row.bit_length()-1
            if j not in pivots:
                pivots[j] = (row,b)
                break
            p,r = pivots[j]
            row ^= p
            b ^= r
        else:
            if b:
                return None
    sol = 0
    for j,(row,b) in sorted(pivots.items()):
        if b ^ ((row&sol).bit_count()%2):
            sol |= 1 << j
    out = [[z for t,z in enumerate(mon) if sol & (1 << (j*len(mon)+t))]
           for j in range(m+1)]
    return dict(polys=out,rank=len(pivots),variables=len(mon)*(m+1),equations=len(rows))


def tables(terms,s):
    out = []
    for poly in terms:
        vals = bytearray(1<<s)
        for z in poly:
            vals[z] ^= 1
        for j in range(s):
            for i in range(len(vals)):
                if i & (1<<j):
                    vals[i] ^= vals[i^(1<<j)]
        out.append(bytes(vals))
    return out


def check_tables(cols,m,s,terms):
    functions = tables(terms,s)
    need(len(functions)==m+1, "missing function")
    allcols = [0]*m+cols
    for x in range(1<<m):
        shifts = [evaluate(allcols[i:i+m],x) for i in range(0,len(allcols),m)]
        outcome = int(x+1 == (1<<m))
        for dirty in range(1<<s):
            y = 0
            for fn,offset in zip(functions,shifts):
                y ^= fn[dirty^offset]
            need(y==outcome, "incorrect readout")
    return dict(states=1<<(s+m), sha256=sha256(b"".join(functions)).hexdigest())
