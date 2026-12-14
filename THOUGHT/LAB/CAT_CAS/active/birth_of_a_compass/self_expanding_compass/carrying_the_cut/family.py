"""Carry a family as boundary pins plus directed implications, with reversible refinements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse a learned search on Q57 while carrying all compatible minimum cuts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public unit graphs in software with a supplied interpretation of the wiring
"""
from wiring import require


def mask(vertices):
    out = 0
    for v in vertices:
        out |= 1<<v
    return out


def bits(z):
    while z:
        low = z & -z
        z ^= low
        yield low.bit_length()-1


def reach(adj,base):
    seen = base
    todo = base
    while todo:
        bit = todo & -todo
        todo ^= bit
        add = adj[bit.bit_length()-1] & ~seen
        todo |= add
        seen |= add
    return seen


class Family:
    def __init__(self,g,sites,flow):
        n,boundary,edges = g
        pos,neg = (int(z,16) for z in flow)
        require(min(pos,neg)>=0 and not pos&neg and
                (pos|neg).bit_length()<=len(edges),"Malformed flow")
        self.universe = (1<<n)-1
        self.forward = [0]*n
        self.backward = [0]*n
        for i,(a,b,c) in enumerate(edges):
            require(c==1,"Nonunit edge")
            if not pos>>i&1:
                self.forward[a] |= 1<<b
                self.backward[b] |= 1<<a
            if not neg>>i&1:
                self.forward[b] |= 1<<a
                self.backward[a] |= 1<<b
        self.left = mask(boundary[j] for j in sites)
        self.right = mask(boundary.values()) ^ self.left

    def condition(self,inside=0,outside=0):
        require(min(inside,outside)>=0 and (inside|outside)<=self.universe,"Invalid pins")
        lo = reach(self.forward,self.left|inside)
        hi = self.universe ^ reach(self.backward,self.right|outside)
        return None if lo & ~hi else (lo,hi)

    def canonical(self):
        limits = self.condition()
        require(limits is not None,"Empty closed family")
        lo,hi = limits
        free = hi^lo
        return (lo,hi,tuple(reach(self.forward,1<<i)&free for i in bits(free)))
