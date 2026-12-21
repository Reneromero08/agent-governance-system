"""Full decision game on raw receipts, ignorant of the proposed reduction.

FRAME: readout
OFF-FRAME: choosing a lower-cost policy after single-use deployments
CARRIER: catalytic_tape
REPRO: python3 -B audit_hedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which trials can settle counterfactual credit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from functools import cache
from itertools import product


def invoice(bit,arm,effect):
    return 2+2*bit+arm*effect


def indices(x):
    while x:
        b = x&-x
        yield b.bit_length()-1
        x ^= b


def masks(x):
    y = x
    while True:
        yield y
        if not y:
            return
        y = (y-1)&x


class Game:
    def __init__(self,n):
        self.n = n
        self.full = (1<<n)-1
        self.half = 1<<n
        self.ones = (1<<self.half)-1
        self.cells = {}
        for i,arm in product(range(n),range(2)):
            by = {}
            for effect,b in product((-1,1),range(1<<n)):
                y = invoice(b>>i&1,arm,effect)
                j = b+(self.half if effect>0 else 0)
                by[y] = by.get(y,0)|(1<<j)
            self.cells[i,arm] = by

    def start(self,family):
        return family|(family<<self.half)

    def mixed(self,w):
        return bool(w&self.ones and w>>self.half)

    @cache
    def buckets(self,old,new):
        if old|new==0:
            return (self.ones|(self.ones<<self.half),)
        bit = (old|new)&-(old|new)
        obs = self.cells[bit.bit_length()-1,int(bool(new&bit))]
        return tuple(c&r for c in self.buckets(old&~bit,new&~bit)
                     for r in obs.values() if c&r)

    @cache
    def actions(self,free):
        # The full batch first, then all strict subsets with both assignments.
        return tuple((free^used,self.buckets(old,used^old)) for used in masks(free)
                     if used for old in masks(used))

    @cache
    def possible(self,w,free,r):
        if not self.mixed(w):
            return True
        if not r or not free:
            return False
        for left,partition in self.actions(free):
            if r==1 and left:
                break
            if all(self.possible(s,left,r-1) for p in partition
                   if self.mixed(s:=w&p)):
                return True
        return False

    def depth(self,family):
        return next((r for r in range(1,self.n+1)
                     if self.possible(self.start(family),self.full,r)),None)

    def fixed(self,family,old):
        w = self.start(family)
        return all(not self.mixed(w&p) for p in self.buckets(old,self.full^old))

    def terminal(self,family,c,p,arm):
        # A prefix reading from a baseline-revealing arm, then the other arm.
        w = self.start(family)
        for i in indices(c):
            y = invoice(p>>i&1,arm,-1)
            w &= self.cells[i,arm][y]
        rest = self.full^c
        return all(not self.mixed(w&k) for k in
                   self.buckets(rest if arm else 0,0 if arm else rest))
