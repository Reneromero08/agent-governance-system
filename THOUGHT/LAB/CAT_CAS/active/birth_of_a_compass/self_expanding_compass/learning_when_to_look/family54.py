"""Keep a union of signed conditional base words in parallel.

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
from collections import Counter


def check(good):
    if not good:
        raise ValueError("invalid signed family")


class Family:
    """Bitplane representation checked against OpenCode Go Flash's scalar alternative."""
    def __init__(self,d,p,multiples,work=None):
        check(type(d) is int and 1<=d<=639 and p in (-1,1) and
              tuple(multiples)==tuple(sorted(set(multiples))) and
              all(type(m) is int and 1<m and m*d<=639 for m in multiples))
        self.work = Counter() if work is None else work
        self.d,self.p = d,p
        end = 1
        self.layout = []
        for m in multiples:
            self.layout.append((m*d,end))
            end += m*d
        self.full = self.alive = (1<<end)-1
        self.limbs = (end+63)//64
        self.base = [None]*d
        self.work["cells"] += d+5*len(multiples)+2*self.limbs

    def change(self,t):
        v = 0
        for width,offset in self.layout:
            v |= 1<<(offset+t%width)
        self.work["columns"] += len(self.layout)*(2+2*self.limbs)
        return v

    def adjust(self,t):
        flip = self.change(t)
        self.work["phase"] += 3+self.limbs
        return flip^self.full if self.p==-1 and (t//self.d)&1 else flip

    def add(self,t,x):
        check(x in (-1,1))
        j = t%self.d
        reversed_sign = self.p<0 and (t//self.d)&1
        anchor = self.change(t)^(self.full if bool(reversed_sign)!=(x<0) else 0)
        self.work["intersect"] += 7+4*self.limbs
        if self.base[j] is None:
            self.base[j] = anchor
        else:
            self.alive &= ~(anchor^self.base[j])
        return self.alive

    def minus(self,t):
        word = self.base[t%self.d]
        self.work["predict"] += 2+2*self.limbs
        if word is None:
            return None
        return (word^self.adjust(t))&self.alive

    def value(self,t):
        check(self.alive)
        bit = self.minus(t)
        return -1 if bit==self.alive else (1 if bit==0 else 0)


class Buyer(Family):
    """Only purchase disagreements that can still matter under a surviving model."""
    def __init__(self,d,p,multiples,work,origin=4096,horizon=128):
        super().__init__(d,p,multiples,work)
        self.targets = range(origin,origin+horizon)
        self.by_cell = {}
        self.relevant = {}
        for t in self.targets:
            self.by_cell.setdefault(t%d,[]).append(t)
        self.work["group"] += 3*horizon
        self.first = {}
        self.locked = None

    def add(self,t,x):
        j = t%self.d
        if j not in self.first:
            self.first[j] = t
        self.work["anchors"] += 2
        return super().add(t,x)

    def query(self,t,share=1):
        j = t%self.d
        self.work["query"] += 4
        if self.base[j] is None:
            return j in self.by_cell
        if not self.alive&1:
            # The unchanged word is impossible. Any observed disagreement
            # now narrows the set of explanations for the exceptional cell.
            return not self.value(t)
        if j not in self.by_cell:
            return False
        first = self.change(self.first[j])
        if j not in self.relevant:
            relevant = 0
            for u in self.by_cell[j]:
                relevant |= self.change(u)^first
                self.work["target"] += 2*self.limbs
            self.relevant[j] = relevant
        useful = (first^self.change(t))&self.relevant[j]&self.alive
        self.work["relevance"] += 4*self.limbs
        return useful.bit_count()>=share

    def forecast(self):
        if not self.alive:
            return None
        if self.locked:
            return self.locked
        answers = []
        for t in self.targets:
            y = self.value(t)
            if not y:
                return None
            answers.append(y)
        self.locked = answers
        self.work["emit"] += len(answers)
        return answers
