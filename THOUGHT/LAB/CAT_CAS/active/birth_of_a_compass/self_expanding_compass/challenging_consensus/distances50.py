"""Generate new clocks from measured distances. This module has no simulator access.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter


def check(ok):
    if not ok:
        raise ValueError("invalid recurrence evidence")


def counts(d,p,observed,future):
    """OpenCode Go Flash proposal. Count assignments, with blanks imposing no constraint."""
    check(d>=1 and p in (-1,1))
    names = {}
    fixed = neg = 0
    def add(t,s,f,n):
        q,r = divmod(t,d)
        bit = names.get(r)
        if bit is None:
            bit = names[r] = 1<<len(names)
        negative = (s<0)^(p<0 and bool(q&1))
        if f&bit and bool(n&bit)!=negative:
            return None
        return f|bit,n|(bit if negative else 0)
    for t,x in observed:
        if x:
            z = add(t,x,fixed,neg)
            if z is None:
                return 0,0
            fixed,neg = z
    total = 1<<(d-fixed.bit_count())
    for t,y in future:
        check(y in (-1,1))
        z = add(t,y,fixed,neg)
        if z is None:
            return total,0
        fixed,neg = z
    return total,1<<(d-fixed.bit_count())


def distances(events,work):
    """Same and opposite sign pairs indexed by positive time difference."""
    plus = minus = same = opposite = 0
    last = events[0][0] if events else 0
    for t,x in events:
        check(t>=last and x in (-1,1))
        gap = t-last
        plus <<= gap
        minus <<= gap
        if x>0:
            same |= plus
            opposite |= minus
            plus |= 1
        else:
            same |= minus
            opposite |= plus
            minus |= 1
        width = (1+(plus|minus).bit_length()//64)
        work["distances"] += 5*width+4
        last = t
    check(not (same|opposite)&1)
    return same,opposite


def propose(events,lower,upper,work):
    """Require direct repeat evidence. Verify every multiple before assigning a score."""
    if not events:
        return []
    same,opposite = distances(events,work)
    span = events[-1][0]-events[0][0]
    nword = 1+span//64
    candidates = (same^opposite)&((1<<(upper+1))-(1<<(lower+1)))
    work["range"] += 6*nword
    result = []
    while candidates:
        bit = candidates&-candidates
        candidates ^= bit
        d = bit.bit_length()-1
        p = -1 if bit&opposite else 1
        work["select"] += 5*nword
        for j in range(2,span//d+1):
            conflict = same if p<0 and j%2 else opposite
            work["reject"] += 4+nword
            if conflict&(1<<(j*d)):
                break
        else:
            repeats = len(events)-len({t%d for t,x in events})
            work["score"] += 2*len(events)+2
            result.append((repeats,-d,p))
    return result


def fold(events,d,p,work):
    cells = [0]*d
    work["fold"] += d+4*len(events)
    for t,x in events:
        v = x*p**(t//d%2)
        check(cells[t%d] in (0,v))
        cells[t%d] = v
    return dict(p=p,cycle=cells,holes=cells.count(0))


def supported(events,limit,work):
    """Does any compatible prior clock remain? No repeat evidence needed here."""
    same,opposite = distances(events,work)
    span = (same|opposite).bit_length()-1
    for d in range(1,limit+1):
        for p in (1,-1):
            for j in range(1,span//d+1):
                conflict = same if p<0 and j%2 else opposite
                work["admit"] += 5+span//64
                if conflict&(1<<(d*j)):
                    break
            else:
                return True
    return False


class Spacings:
    """Each column is a positive lag. A plane is one bit of every count."""
    def __init__(self,lower,upper):
        check(0<=lower<upper)
        self.field = (1<<(upper+1))-(1<<(lower+1))
        self.upper = upper
        self.last = None
        self.plus = self.minus = self.same = self.opposite = self.dead = 0
        self.planes = []

    def add(self,t,x,work):
        check(x in (-1,1) and (self.last is None or self.last<t))
        gap = 0 if self.last is None else t-self.last
        self.last = t
        mask = (1<<(self.upper+1))-1
        self.plus = (self.plus<<gap)&mask
        self.minus = (self.minus<<gap)&mask
        current,reverse = (self.plus,self.minus) if x>0 else (self.minus,self.plus)
        self.same |= current
        self.opposite |= reverse
        if x>0:
            self.plus |= 1
        else:
            self.minus |= 1
        # Conflicting direct votes can never recover. Ripple carries across
        # planes but never between neighboring lags.
        self.dead |= self.same&self.opposite
        inc = (current|reverse)&self.field&~self.dead
        limbs = 1+self.upper//64
        work["shift"] += 15*limbs
        i = 0
        while inc:
            if i==len(self.planes):
                self.planes.append(0)
            self.planes[i],inc = self.planes[i]^inc,self.planes[i]&inc
            i += 1
            work["increase"] += 2*limbs

    def hits(self,level,work):
        check(level>0)
        if len(self.planes)<level.bit_length():
            return 0
        mask = self.field&~self.dead
        for i,plane in enumerate(self.planes):
            mask = mask&plane if (level>>i)&1 else mask|plane
        work["at_least"] += (4+len(self.planes))*(1+self.upper//64)
        return mask&self.field&~self.dead

    def emerge(self,events,level,work):
        raw = self.hits(level,work)
        candidates = []
        while raw:
            bit = raw&-raw
            raw ^= bit
            d = bit.bit_length()-1
            p = -1 if bit&self.opposite else 1
            # A direct comparison is insufficient after erasures. A hidden
            # conflict between observations two or more periods apart kills it.
            total,_ = counts(d,p,events,[])
            work["verify"] += (7+len(events)*8)*(1+d//64)
            if total:
                evidence = len(events)-d+total.bit_length()-1
                candidates.append((evidence,-d,p))
            else:
                self.dead |= bit
        return max(candidates,default=None)
