"""One-bit launch learner. The only service interface is read(mask).

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B audit_keystone.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, prospective cut discovery and self-designed threshold tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from functools import lru_cache


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def cheapest(prices,receipts):
    full = (1<<len(prices))-1
    demands = []
    for c in sorted({full^q for q,y in receipts if not y},key=lambda c:(c.bit_count(),c)):
        if not c:
            return None
        if not any(d&c==d for d in demands):
            demands.append(c)
    # Adding a handle removes every group that contains it.
    @lru_cache(maxsize=None)
    def best(groups):
        if not groups:
            return 0,0
        ans = None
        for bit in bits(groups[0]):
            cost,mask = best(tuple(d for d in groups if not d&bit))
            item = (cost+prices[bit.bit_length()-1],mask|bit)
            if ans is None or item<ans:
                ans = item
        return ans
    x = best(tuple(demands))[1]
    best.cache_clear()
    return x


def compile_tree(m,base,hist):
    # Positions are one-based. A leaf m+1 means no prefix succeeded.
    weights = [1]*(m+1)
    for i,mass in enumerate(hist):
        weights[((2*i+1)*(m+1))//128] += mass
    prefix = [0]
    for x in weights:
        prefix.append(prefix[-1]+x)
    val = [[0]*(m+2) for _ in range(m+2)]
    split = [[0]*(m+2) for _ in range(m+2)]
    for i in reversed(range(1,m+1)):
        row = val[i]
        for j in range(i+1,m+2):
            total = prefix[j]-prefix[i-1]
            best = None
            for k in range(i,j):
                v = row[k]+val[k+1][j]+(64+base+k)*total
                if best is None or v<best:
                    best = v
                    split[i][j] = k
            row[j] = best
    return split


def refine(start,full,hist,mode,ask):
    free = list(bits(full^start))
    base = start
    steps = []
    while free:
        m = len(free)
        phase = int(bool(steps))
        splits = None
        if mode in ('live','neg','uniform'):
            splits = compile_tree(m,base.bit_count(),hist[phase])
        lo,hi = 1,m+1
        pivots = []
        while lo<hi:
            if splits is not None:
                k = splits[lo][hi]
            else:
                k = lo if mode=='linear' else (lo+hi)//2
            pivots.append(k)
            if ask(base|sum(free[:k])):
                hi = k
            else:
                lo = k+1
        steps.append([m,lo,pivots])
        if mode in ('live','neg'):
            hist[phase][64*(2*lo-1)//(2*(m+1))] += 1
        base |= sum(free[:lo-1])
        free = free[lo:]
    return full^base,steps


def order(prices,receipts,hist,mode,read,hook=None):
    full = (1<<len(prices))-1
    def ask(mask):
        for x,y in reversed(receipts):
            if (y and x&mask==x) or (not y and x&mask==mask):
                return y
        y = read(mask)
        receipts.append([mask,y])
        return y
    skip = mode=='direct'
    blocks = []
    while True:
        proposal = cheapest(prices,receipts)
        if proposal is None or ask(proposal):
            return proposal,blocks
        if skip:
            skip = False
            continue
        if hook:
            hook(receipts,hist)
        begin = len(receipts)
        cut,steps = refine(proposal,full,hist,mode,ask)
        blocks.append(dict(proposal=proposal,cut=cut,begin=begin,end=len(receipts),steps=steps))
        skip = mode=='direct'
