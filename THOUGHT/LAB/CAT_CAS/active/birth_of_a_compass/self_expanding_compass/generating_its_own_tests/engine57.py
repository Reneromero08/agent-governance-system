"""Measure an unbounded tape through its free future classes.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from cost56 import Cost


class Planner:
    def __init__(self,d,p,program,work,top=639):
        self.d,self.p,self.work = d,p,work
        self.scope,self.search,self.confirm,self.order = program
        self.laws = [Cost(d,p,m,work) for m in range(2,top//d+1)]
        self.alive = len(self.laws)
        self.limbs = 1
        self.locked = None
        self.mixed = set()
        self.observed = set()
        self.occupied = 0
        self.group = None
        for law in self.laws:
            law.missing = min(law.width,128)
        work["setup"] += 4*len(self.laws)+14

    def add(self,t,x):
        j = t%self.d
        self.observed.add(j)
        self.occupied = len(self.observed)
        self.locked = None
        live = []
        self.work["revise"] += 6+10*len(self.laws)
        for law in self.laws:
            old = law.price
            fresh = not law.seen[t%law.width]
            if law.add(t,x):
                live.append(law)
                if fresh and (t-4096)%law.width<128:
                    law.missing -= 1
                if law.price>old:
                    self.mixed.add(j)
        if self.order or len(live)!=self.alive:
            self.group = None
        self.laws = live
        self.alive = len(live)
        return self.alive

    def primary(self):
        if self.group is None:
            self.work["decide"] += 2
            if self.scope==2:
                self.group = self.laws
            elif self.scope==1:
                # Minimal live divisors are a heuristic. A proper multiple can
                # still depart from its divisor on any unobserved class.
                self.group = []
                for law in self.laws:
                    self.work["divides"] += 2+2*len(self.group)
                    if all(law.m%a.m for a in self.group):
                        self.group.append(law)
            elif self.order:
                self.work["choose"] += 2*len(self.laws)
                self.group = [min(self.laws,key=lambda a:(a.price,a.m))]
            else:
                self.group = self.laws[:1]
        return self.group

    def vote(self,t,group):
        y = 0
        for law in group:
            x = law.seen[t%law.width]
            self.work["votes"] += 5
            if not x or (y and y!=x):
                return 0
            y = x
        return -y if self.p<0 and (t//self.d)%2 else y

    def value(self,t):
        return self.vote(t,self.primary())

    def query(self,t,share=1):
        # Adapted from Flash. A single reading may kill one unseen-class
        # competitor under each of several periods, at one price.
        self.work["ask"] += 5
        if self.confirm and self.alive>1 and t%self.d in self.mixed and not self.vote(t,self.laws):
            return True
        group = self.primary()
        for law in group:
            self.work["tests"] += 6
            if (t-4096)%law.width<128 and not law.seen[t%law.width]:
                return True
        if not self.search or len(group)==self.alive:
            return False
        hits = 0
        for law in self.laws:
            self.work["hedge"] += 6
            if (t-4096)%law.width<128 and not law.seen[t%law.width]:
                hits += 1
                self.work["deadline"] += 5
                if self.search==2 or hits>=2 or t+law.width>=4063:
                    return True
        return False

    def forecast(self):
        if not self.alive:
            return
        group = self.primary()
        self.work["ready"] += len(group)
        if any(a.missing for a in group):
            return
        out = []
        for t in range(4096,4224):
            x = self.vote(t,group)
            if not x:
                return
            out.append(x)
        self.work["emit"] += len(out)
        self.locked = out
        return out

    def state(self):
        return [[a.m,a.price,a.missing] for a in self.laws]


def expand(events,d,p,program,work):
    planner = Planner(d,p,program,work)
    for t,x in events:
        if not planner.add(t,x):
            break
    return planner
