"""Online signed clock with packed comparison by DeepSeek Flash via OpenCode Go.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from collections import Counter


def match(P, N, d, support, inverse):
    m = (1 << d) - 1
    p0, p1 = P & m, (P >> d) & m
    n0, n1 = N & m, (N >> d) & m
    occ = (P | N) & m & ((P | N) >> d)
    if occ.bit_count() < support:
        return 0
    if ((p0 & p1) | (n0 & n1)) == occ:
        return 1
    if inverse and ((p0 & n1) | (n0 & p1)) == occ:
        return -1
    return 0


class Phase:
    """Relative to the installation at t, slot j describes t-j."""
    def __init__(self, program):
        self.support,self.cooldown,self.depth,self.inverse = program
        self.P = self.N = self.last = self.next_search = 0
        self.t = -1
        self.cycle = []
        self.events = []
        self.work = Counter()

    def location(self,t):
        period,slot = divmod(self.origin-t,len(self.cycle))
        return slot,self.polarity if period%2 else 1

    def lookup(self,t):
        slot,sign = self.location(t)
        return sign*self.cycle[slot]

    def export(self):
        if self.cycle:
            return [self.polarity,[self.lookup(self.t+1+j) for j in range(len(self.cycle))]]
        return None

    def observed(self,j):
        return ((self.P>>j)&1)-((self.N>>j)&1)

    def search(self):
        self.next_search = self.t+self.cooldown
        for d in range(1,self.depth+1):
            self.work["scan"] += 1
            p = match(self.P,self.N,d,self.support,self.inverse)
            if p:
                self.origin,self.polarity = self.t,p
                self.cycle = [self.observed(j) or p*self.observed(j+d) for j in range(d)]
                self.events.append((self.t,"write",d,p))
                self.work["write"] += d
                return

    def feed(self,x):
        self.work["feed"] += 1
        self.t += 1
        limit = (1<<128)-1
        self.P = ((self.P<<1)|(x>0))&limit
        self.N = ((self.N<<1)|(x<0))&limit
        if x and self.cycle:
            j,sign = self.location(self.t)
            if self.cycle[j]==0:
                self.cycle[j] = sign*x
                self.work["fill"] += 1
            elif self.cycle[j]!=sign*x:
                self.events.append((self.t,"drop",len(self.cycle),self.polarity))
                self.work["drop"] += 1
                self.cycle = []
        if not self.cycle and x*self.last<0 and self.t>=self.next_search:
            self.search()
        self.last = x or self.last
        if not self.cycle:
            return self.last
        self.work["lookup"] += 1
        return self.lookup(self.t+1) or self.last
