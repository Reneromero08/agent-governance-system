"""Decode only the permitted bit given a fitted map and later anonymous task.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run85.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer cross-view identity before selecting failure memory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from math import prod
from audit84 import extensions
from reader82 import BITS, FAIL


def decoder(rows,z,renamed,mapping):
    x,origin = rows[0]
    known = dict(rows)
    known[z] = [renamed[mapping.index(i)] for i in range(6)]
    mass = extensions(known,list(known))
    impossible = any(mass(j,())==0 for j in range(6))

    def score(t,g,a,target,guard):
        u = x^(1<<a)
        T,G = mapping[target],mapping[guard]
        absent = {t,g}-{T,G}
        result = {}
        for h in FAIL:
            obs = {t:((u,origin[t]^(h//2)),),g:((u,origin[g]^(h%2)),)}
            factor = 0 if impossible else prod(mass(j,obs[j]) for j in absent)
            values = []
            for i in BITS:
                y = z^(1<<i)
                p = mass(T,obs.get(T,())+((y,1-known[z][T]),))
                q = mass(G,obs.get(G,())+((y,known[z][G]),))
                values.append(p*q*factor)
            result[h] = values
        return result
    return score


def select(scores,code,bit):
    def encode(h):
        return (h//2,h%2,int(h==1),0,h)[code]
    allowed = [h for h in FAIL if encode(h)==bit]
    if not allowed:
        raise ValueError("invalid bit")
    return max(BITS,key=lambda i:sum(scores[h][i] for h in allowed))
