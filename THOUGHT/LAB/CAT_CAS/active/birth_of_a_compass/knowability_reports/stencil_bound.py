"""Certify a minimum number of sequential reconfigurations.

FRAME: readout
OFF-FRAME: one-bit measurement design for unknown equality partitions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_stencil.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discoveries to measure before the task is known
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software measurement on archived fragments
"""
from fractions import Fraction
from math import lcm


def dependence(rows,start,t):
    # Orthogonalize the columns exactly. A zero column is enough too.
    basis = {}
    for j in range(start,t):
        col = {i:Fraction(1) for i,q in enumerate(rows) if j in q}
        expr = {j:Fraction(1)}
        while col:
            pivot = min(col)
            factor = col[pivot]
            if pivot not in basis:
                basis[pivot] = ({i:x/factor for i,x in col.items()},
                                {i:x/factor for i,x in expr.items()})
                break
            vector,linear = basis[pivot]
            for target,src in ((col,vector),(expr,linear)):
                for i,x in src.items():
                    val = target.get(i,0)-x*factor
                    if val:
                        target[i] = val
                    else:
                        target.pop(i,None)
        else:
            den = lcm(*(x.denominator for x in expr.values()))
            return {i:int(x*den) for i,x in expr.items()}
    raise AssertionError('no dependence')


def reply(seq,t,qs):
    return tuple(any(seq[j]==seq[t] for j in q) for q in qs)


def knockout(labels,programs,start):
    for t in range(start,len(labels)):
        if len(programs[t])>=t-start:
            continue
        coeff = dependence(programs[t],start,t)
        assert coeff and all(sum(coeff.get(j,0) for j in q)==0 for q in programs[t])
        low = [j for j,x in coeff.items() if x<0]
        high = [j for j,x in coeff.items() if x>0]
        # Earlier raw identities are untouched and shared across rivals.
        one = labels[:start]+list(range(256+start,256+len(labels)))
        for j in low:
            one[j] = 600
        for j in high:
            one[j] = 601
        two = one.copy()
        one[t],two[t] = 600,601
        assert any((one[j]==one[t])!=(two[j]==two[t]) for j in range(t))
        assert all(reply(one,i,p)==reply(two,i,p) for i,p in enumerate(programs))
        return dict(start=start,index=t,bits=len(programs[t]),relation=sorted(coeff.items()))
    return None


def bounds(klist,counts):
    budget = sum(counts)
    # Grant exact previous classes after every batch. For each possible
    # starting position precompute the price of every possible batch end.
    n = len(klist)-1
    result = {}
    for cap in (False,True):
        cost = []
        for i,k in enumerate(klist[:-1]):
            row = [0]
            for d in range(n-i):
                floor = max(d+int(k>0),(k+d).bit_length())
                if cap:
                    floor = max(floor,(k+d+1)//2)
                row.append(row[-1]+floor)
            cost.append(row)
        frontier = [0]+[10**9]*n
        best = []
        for b in range(1,17):
            frontier = [10**9]+[min((frontier[i]+cost[i][j-i] for i in range(b-1,j)),
                                      default=10**9) for j in range(1,n+1)]
            best.append(frontier[n])
        assert best[-1]<=budget
        result['three' if cap else 'any'] = dict(
            minimum=next(i+1 for i,x in enumerate(best) if x<=budget),
            floors=best,
            strict=[i for i in range(16,n,16)
                    if cost[i-16][32]>sum(counts[i-16:i+16])])
    return result
