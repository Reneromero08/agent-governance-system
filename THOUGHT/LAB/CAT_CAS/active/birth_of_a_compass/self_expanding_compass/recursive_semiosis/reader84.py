"""Compare possible memories from the visible rows alone.

FRAME: bridge
CONSTRUCTION INPUTS: visible source rows, source action and feedback, then fresh state and changed goal, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run84.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer one failed intervention across states and roles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from functools import lru_cache
from math import comb
from reader82 import MASKS, BITS, FAIL


def policy(rows, z, lamps):
    x, origin = rows[0]
    visible = rows+[(z,lamps)]

    @lru_cache(None)
    def terms(j):
        out = []
        for m in MASKS:
            cells = {}
            for y, obs in visible:
                if cells.setdefault(y&m,obs[j]) != obs[j]:
                    break
            else:
                w = (280//comb(8,m.bit_count())) << (len(visible)-len(cells))
                out.append((m,cells,w))
        return out

    @lru_cache(None)
    def predict(j,a,change):
        # Return evidence mass and mass of a toggle at each new neighbor.
        total, scores = 0, [0]*8
        for m,cells,w in terms(j):
            table = cells
            if change is not None:
                key = (x^(1<<a)) & m
                bit = origin[j]^change
                if key in cells and cells[key]!=bit:
                    continue
                if key not in cells:
                    table = cells.copy()
                    table[key] = bit
                else:
                    w *= 2
            else:
                w *= 2
            total += 2*w
            for i in BITS:
                y = (z^(1<<i)) & m
                scores[i] += w if y not in table else 2*w*(table[y]^lamps[j])
        return total,scores

    def decide(t,g,a,new_guard,other):
        guard, changes = predict(new_guard,None,None)
        stable = [guard-v for v in changes]

        def rank(j,change,exclude=None):
            _,v = predict(j,a if change is not None else None,change)
            return max((i for i in BITS if i!=exclude),key=lambda i:v[i]*stable[i])

        # Old goal (t,g) becomes (g,new_guard). The unrelated old target
        # contributes a scalar when both source responses are known.
        old = [predict(t,a,k)[0] for k in (0,1)]
        shared = [predict(g,a,k) for k in (0,1)]
        joint = {h:[old[h//2]*v*stable[i] for i,v in enumerate(shared[h%2][1])]
                 for h in FAIL}
        binary = max(BITS,key=lambda i:sum(joint[h][i] for h in FAIL))
        full = {h:max(BITS,key=joint[h].__getitem__) for h in FAIL}
        compressed = [rank(g,k) for k in (0,1)]
        null = rank(other,None)
        _,independent = predict(other,None,None)
        null_full = {h:max(BITS,key=lambda i:old[h//2]*shared[h%2][0]*independent[i]*stable[i])
                     for h in FAIL}
        return compressed, full, binary, rank(g,None), rank(g,None,a), null, null_full
    return decide
