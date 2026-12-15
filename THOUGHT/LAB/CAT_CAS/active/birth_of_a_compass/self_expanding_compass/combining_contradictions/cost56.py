"""A common period with any number of free sign edits. Adapted from a Flash worker.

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


class Cost:
    def __init__(self,d,p,m,work):
        if d<1 or p not in (-1,1) or m<1:
            raise ValueError("period")
        self.d,self.p,self.m = d,p,m
        self.width = d*m
        self.work = work
        self.seen = [0]*self.width
        self.balance = [0]*d
        self.price = 0
        self.possible = True
        self.occupied = 0
        work["init"] += d+self.width+8

    def add(self,t,x):
        if x not in (-1,1) or not self.possible:
            raise ValueError("sign")
        k = t%self.width
        z = -x if self.p<0 and (t//self.d)%2 else x
        self.work["visit"] += 6
        if self.seen[k]:
            self.possible = self.seen[k]==z
            return self.possible
        self.seen[k] = z
        j = k%self.d
        self.price += self.balance[j]*z<0
        self.balance[j] += z
        self.occupied += 1
        self.work["balance"] += 7
        return True

    def value(self,t,cap):
        if not self.possible or self.price>cap:
            raise ValueError("dead")
        z = self.seen[t%self.width]
        self.work["predict"] += 5
        if not z:
            v = self.balance[t%self.d]
            self.work["spare"] += 4
            if self.price<cap or not v:
                return 0
            z = 1 if v>0 else -1
        return -z if self.p<0 and (t//self.d)%2 else z


def replay(events,d,p,m,work):
    candidate = Cost(d,p,m,work)
    for t,x in events:
        if not candidate.add(t,x):
            return
    return candidate
