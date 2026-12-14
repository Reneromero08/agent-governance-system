"""Generate a bank of online tests from the fitted triple indices.

FRAME: bridge
CONSTRUCTION INPUTS: the fitted polynomial, templates for index relations and a history of actual votes
VERIFICATION INPUTS: priced practice, lag ablations and fresh hidden schedules
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from itertools import product
from trust40 import TERMS, vote, require, width


def infer(policy):
    # Fit the two integer coefficients of c = p*a + q*b. Use positive
    # cubic terms only. Inputs are the selected coefficients, never test rows.
    examples = [(w,tuple(i+1 for i in TERMS[k])) for k,w in policy[2] if w>0 and len(TERMS[k])==3]
    candidates = sorted((sum(w for w,(a,b,c) in examples if p*a+q*b!=c),abs(p)+abs(q),p,q)
                        for p,q in product(range(-3,4),repeat=2))
    err,_,p,q = candidates[0]
    require(err==0 and candidates[1][0]>0 and (p,q)==(1,1),"no unique additive generator")
    return dict(p=p,q=q,examples=examples,best=candidates[:4],width=width(policy[2]))


class Lag:
    """An agreement test at each distance. Blank observations still advance time."""
    def __init__(self,params):
        self.length,self.window,self.prior,self.threshold,self.fallback = params
        self.history = [0]*(self.window+self.length)
        self.credit = [0]*self.length
        self.count = [0]*self.length

    def advance(self,x):
        h = self.history
        best = None
        tally = 0
        # At forecast time t this adds the most recent product
        # x(t-1)*x(t-1-d), expiring the pair just beyond the window.
        for j in range(self.length):
            distance = j+1
            add = x*h[j]
            old = h[self.window-1]*h[self.window-1+distance]
            self.credit[j] += add-old
            self.count[j] += abs(add)-abs(old)
            z,n = self.credit[j],self.count[j]
            source = x if j==0 else h[j-1]
            if not source or not z:
                continue
            score,den = z*z,n+self.prior
            if best is None or score*best[1]>best[0]*den:
                best = score,den,distance
                tally = source*z
        self.history = [x]+h[:-1]
        if best is None or 4*best[0]<=self.threshold*best[1]:
            return self.fallback*x,0
        return (1 if tally>0 else -1),best[2]


def serve(book,policy,params):
    reg = Lag(params)
    arm,work,changes = 17,0,0
    events = []
    for i,(_,_,fees,sites) in enumerate(book):
        work += fees[arm]
        if i+1<len(book):
            signal = vote(policy[0],arm,sites[arm])
            predicted,d = reg.advance(signal)
            nxt = arm if not predicted else 16+int(predicted>0)
            changes += int(nxt!=arm)
            work += 1+int(nxt!=arm)
            events.append((arm,signal,predicted,d,nxt))
            arm = nxt
    return work,changes,events
