"""Exact local factorization. Each legal perturbation changes only one base coordinate.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run55.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to reconsider an inherited rule and compress competing explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""


class Local:
    def __init__(self,d,p,ms,work,origin=4096,horizon=128):
        if not (d>0 and p in (1,-1) and all(1<m and m*d<=639 for m in ms)
                and tuple(sorted(set(ms)))==ms):
            raise ValueError("invalid law")
        self.d,self.p,self.ms,self.work = d,p,ms,work
        self.start,self.stop = origin,origin+horizon
        self.anchor = [None]*d
        self.first = [0]*d
        self.bits = sum(ms)
        self.full = (1<<self.bits)-1
        self.mask = [self.full]*d
        self.relevant = [None]*d
        self.capacity = self.alive = 1+d*self.bits
        self.occupied = 0
        self.mixed = None
        self.dictionary = {}
        self.locked = None
        self.limbs = 1+self.bits//64
        work["allocate"] += 4*d+len(ms)+10+self.limbs

    def column(self,q):
        self.work["lookup_col"] += 1
        if q not in self.dictionary:
            offset = value = 0
            for m in self.ms:
                value |= 1<<(offset+q%m)
                offset += m
            self.work["construct"] += (3+2*self.limbs)*len(self.ms)+2
            self.dictionary[q] = value
        return self.dictionary[q]

    def add(self,t,x):
        if x not in (-1,1) or not self.alive:
            raise ValueError("bad measurement")
        q,j = divmod(t,self.d)
        z = x*self.p if q&1 else x
        self.work["anchor"] += 6
        if self.anchor[j] is None:
            self.anchor[j] = z
            self.first[j] = self.column(q)
            self.occupied += 1
            return self.alive
        same = z==self.anchor[j]
        if self.mixed is not None and j!=self.mixed:
            if not same:
                self.alive = 0
            return self.alive
        split = self.first[j]^self.column(q)
        survivors = self.mask[j] & (~split if same else split)
        if not same or self.mixed is not None:
            self.mixed = j
            self.alive = survivors.bit_count()
        else:
            self.alive -= self.mask[j].bit_count()-survivors.bit_count()
        self.mask[j] = survivors
        self.work["filter"] += 4+5*self.limbs
        return self.alive

    def value(self,t):
        if not self.alive:
            raise ValueError("no survivor")
        q,j = divmod(t,self.d)
        anchor = self.anchor[j]
        self.work["sign"] += 6
        if anchor is None:
            return 0
        y = anchor*self.p if q&1 else anchor
        if self.mixed is not None and self.mixed!=j:
            return y
        split = (self.first[j]^self.column(q))&self.mask[j]
        self.work["test"] += 4*self.limbs
        if not split:
            return y
        return -y if self.mixed==j and split==self.mask[j] else 0

    def query(self,t,share=1):
        q,j = divmod(t,self.d)
        self.work["query"] += 6
        start = self.start+(j-self.start)%self.d
        if self.anchor[j] is None:
            return start<self.stop
        if self.mixed is not None:
            return not self.value(t)
        if start>=self.stop or not self.mask[j]:
            return False
        if self.relevant[j] is None:
            union = 0
            for u in range(start,self.stop,self.d):
                union |= self.first[j]^self.column(u//self.d)
                self.work["target"] += 1+2*self.limbs
            self.relevant[j] = union
        bits = (self.first[j]^self.column(q))&self.mask[j]&self.relevant[j]
        self.work["useful"] += 4*self.limbs
        return bits.bit_count()>=share

    def forecast(self):
        if not self.alive:
            return None
        if self.locked is None:
            result = []
            for t in range(self.start,self.stop):
                value = self.value(t)
                if not value:
                    return None
                result.append(value)
            self.work["emit"] += len(result)
            self.locked = result
        return self.locked
