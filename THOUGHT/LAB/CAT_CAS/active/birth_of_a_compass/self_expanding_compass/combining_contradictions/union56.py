"""Explore a family of shared periods after its first contradictory residue.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run56.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how contradictions combine and use them to challenge a confident forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from cost56 import Cost


class Union:
    def __init__(self,d,p,spec,work):
        self.d,self.p,self.work = d,p,work
        self.laws = [(Cost(d,p,m,work),k) for m,k in spec if m*d<=639]
        self.alive = len(self.laws)
        self.limbs = 1
        self.locked = None
        self.start = 4096
        self.stop = 4224
        self.observed = set()
        self.mixed = set()
        self.occupied = 0
        work["construct_union"] += 3*len(spec)+8

    def add(self,t,x):
        j = t%self.d
        self.observed.add(j)
        self.occupied = len(self.observed)
        live = []
        self.work["add_union"] += 4+4*len(self.laws)
        for law,cap in self.laws:
            old = law.price
            if law.add(t,x) and law.price<=cap:
                live.append((law,cap))
                if law.price>old:
                    self.mixed.add(j)
        self.laws = live
        self.alive = len(live)
        return self.alive

    def value(self,t):
        y = None
        for law,cap in self.laws:
            z = law.value(t,cap)
            self.work["vote"] += 3
            if not z or (y is not None and z!=y):
                return 0
            y = z
        return y

    def query(self,t,share=1):
        # A target may be forced by one multiple but unobserved in
        # another. Among disagreeing periods, also test signed conflicts
        # at known mixed positions, including outside the horizon.
        self.work["cross"] += 4
        if self.alive>1 and t%self.d in self.mixed:
            if not self.value(t):
                return True
        y = None
        for law,cap in self.laws:
            self.work["overlap"] += 4
            if self.start+(t-self.start)%law.width>=self.stop:
                continue
            z = law.value(t,cap)
            self.work["separate"] += 3
            if not z or (y is not None and z!=y):
                return True
            y = z
        return False

    def forecast(self):
        if not self.alive:
            return
        if self.locked is not None:
            return self.locked
        out = []
        for t in range(self.start,self.stop):
            x = self.value(t)
            if not x:
                return
            out.append(x)
        self.work["emit"] += len(out)
        self.locked = out
        return self.locked


def expand(events,d,p,spec,work):
    new = Union(d,p,spec,work)
    for t,x in events:
        if not new.add(t,x):
            break
    return new
