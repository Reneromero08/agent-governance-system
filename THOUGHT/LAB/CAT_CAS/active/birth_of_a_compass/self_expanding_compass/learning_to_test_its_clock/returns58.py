"""Recover clocks without a nominated base. Dates are absolute and blanks carry no sign.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
TOP = 639
ORIGIN = 4096
SIZE = 128


def search(events,work,level=1,top=TOP):
    # Adapt the Flash lag sieve. Build the set of occupied differences
    # with one shifted bitset per observation, rather than all pairs.
    # An unobserved direct lag may still have several return tests.
    if level<1:
        raise ValueError("need observable returns")
    if len(events)<=level:
        return []
    first = events[0][0]
    span = events[-1][0]-first
    words = 1+span//64
    up = down = 0
    for t,x in events:
        bit = 1<<(t-first)
        if x>0:
            up |= bit
        else:
            down |= bit
    same = diff = 0
    for t,x in events:
        a,b = (up,down) if x>0 else (down,up)
        same |= a>>(t-first)
        diff |= b>>(t-first)
    work["lag"] += (6*words+5)*len(events)+4*words
    lengths = min(span,top)
    width = 1+lengths//64
    maybe = ((1<<(lengths+1))-2)&~(same&diff)
    taken = up|down
    work["mask"] += 3*width+3*words
    candidates = []
    while maybe:
        bit = maybe&-maybe
        maybe ^= bit
        h = bit.bit_length()-1
        plus,minus = not (diff&bit),not (same&bit)
        work["sieve"] += 6*width+4
        for k in range(2,span//h+1):
            off = 1<<(k*h)
            work["multiples"] += 6+3*(1+k*h//64)
            if diff&off:
                plus = False
                if k%2==0:
                    minus = False
            if k%2 and same&off:
                minus = False
            if not (plus or minus):
                break
        if not (plus or minus):
            continue
        field,step = taken,h
        while step<=span:
            field |= field>>step
            step *= 2
            work["fold"] += 2*words+2
        save = len(events)-(field&((1<<h)-1)).bit_count()
        work["mass"] += 5+3*(1+h//64)
        if save>=level:
            if plus:
                candidates.append((save,h,1))
            if minus:
                candidates.append((save,h,-1))
    work["sort"] += 3*len(candidates)*(1+len(candidates).bit_length())
    candidates.sort(key=lambda v:(-v[0],v[1],-v[2]))
    return candidates


class Return:
    def __init__(self,events,spec,work):
        self.margin,self.h,self.p = spec
        self.work = work
        self.hits = 0
        self.seeds = {}
        for t,x in events:
            if not self.observe(t,x):
                raise ValueError("false period")
        if self.hits!=self.margin:
            raise ValueError("false score")

    def value(self,t):
        self.work["read"] += 6
        q,j = divmod(t,self.h)
        x = self.seeds.get(j,0)
        return -x if q%2 and self.p<0 else x

    def observe(self,t,x):
        self.work["align"] += 8
        q,j = divmod(t,self.h)
        z = -x if q%2 and self.p<0 else x
        if j in self.seeds:
            self.hits += 1
            return self.seeds[j]==z
        self.seeds[j] = z
        return True

    def output(self):
        y = [self.value(t) for t in range(ORIGIN,ORIGIN+SIZE)]
        self.work["ready"] += SIZE
        if all(y):
            return [1,[1,*y]]


def best(events,level,work):
    options = search(events,work,level)
    return Return(events,options[0],work) if options else None
