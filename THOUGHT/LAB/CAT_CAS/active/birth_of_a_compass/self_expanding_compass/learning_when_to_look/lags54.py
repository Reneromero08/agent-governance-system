"""Count direct lag support in parallel. Confirm every candidate on all paid signs.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid chronologies, reassembled words, erasures and synthetic interventions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run54.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how to schedule measurements before committing to a law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""


class Lags:
    def __init__(self,level,work):
        self.field = ((1<<640)-1)^((1<<57)-1)
        self.lower = level
        self.last = None
        self.plus = self.minus = 0
        self.all = (1<<640)-1
        self.counts = {1:[],-1:[]}
        self.excluded = {1:0,-1:0}
        self.work = work
        work["lag_init"] += 60

    def add(self,t,x):
        gap = t-self.last if self.last is not None else 0
        self.plus = (self.plus<<gap)&self.all
        self.minus = (self.minus<<gap)&self.all
        self.last = t
        self.work["shift"] += 80
        for p,field in ((x,self.plus),(-x,self.minus)):
            carry = field&self.field
            planes = self.counts[p]
            i = 0
            while carry:
                if len(planes)==i:
                    planes.append(0)
                planes[i],carry = planes[i]^carry,planes[i]&carry
                self.work["inc"] += 20
                i += 1
        if x==1:
            self.plus |= 1
        else:
            self.minus |= 1

    def threshold(self,p):
        planes = self.counts[p]
        if len(planes)<self.lower.bit_length():
            return 0
        live = self.field
        for i,r in enumerate(planes):
            live = (live&r) if (self.lower>>i)&1 else (live|r)
        self.work["threshold"] += 10*(2+len(planes))
        return live&self.field&~self.excluded[p]

    def nominations(self):
        pos,neg = self.threshold(1),self.threshold(-1)
        pending = pos|neg
        while pending:
            b = pending&-pending
            pending ^= b
            d = b.bit_length()-1
            self.work["nominate"] += 60
            if pos&b:
                yield d,1
            if neg&b:
                yield d,-1

    def retire(self,d,p):
        # Eliminate only the falsified signed width. The other sign may still fit.
        self.excluded[p] |= 1<<d
        self.work["retire"] += 20
