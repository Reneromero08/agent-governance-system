"""Compile clauses into dated experiments on a leading clock and its rivals.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
from collections import defaultdict
from source59 import require
from grammar59 import fields
from buyer58 import AUDIT

W = (AUDIT+63)//64
LIMIT = (1<<AUDIT)-1


def contest(k):
    # Input wire order is fixed by the interface to the two sign anchors
    # (0,1) and the two slots a question would join (2,3).
    return fields(k)


def apply(rule,a,b,work):
    # One bit per date. Each operand is a pair of signs of the form
    # (dates forced positive, dates forced negative).
    if rule is None:
        work["condition"] += 3*W
        return (a[0]|b[0]) & (a[1]|b[1])
    if not rule:
        return 0
    registers = {(0,2):a[0],(1,2):a[1],(0,3):b[0],(1,3):b[1]}
    answer = 0
    for clause in rule:
        hit = LIMIT
        for name in clause:
            hit &= registers.get(name,0)
        answer |= hit
        work["condition"] += (1+len(clause))*W+len(clause)
    return answer


def pack(events,work):
    # Mutable bytes for construction. Charge conversion to machine words.
    size = (events[-1][0]//8)+1
    pos,neg = bytearray(size),bytearray(size)
    for t,x in events:
        row = pos if x>0 else neg
        row[t//8] |= 1<<(t%8)
    work["build"] += 4*size+6*len(events)
    return int.from_bytes(pos,"little"),int.from_bytes(neg,"little")


def fold(a,h,p,width,work):
    u,v = a
    if p<0:
        u,v = u|(v>>h),v|(u>>h)
    else:
        u,v = u|(u>>h),v|(v>>h)
    work["folds"] += 4*((width+63)//64)
    step = 2*h
    while step<width:
        u,v = u|(u>>step),v|(v>>step)
        work["folds"] += 4*((width+63)//64)
        step *= 2
    return u,v


def forecast(bits,h,p,width,work):
    u,v = fold(bits,h,p,width,work)
    mask = (1<<h)-1
    u,v = u&mask,v&mask
    work["compress"] += 7*((h+63)//64)
    if u&v:
        return None
    used = (u|v).bit_count()
    # Spread the signed slot labels by whole-cycle doubling.
    if p<0:
        u,v = u|(v<<h),v|(u<<h)
        work["copy_word"] += 4*((2*h+63)//64)
        h *= 2
    while h<AUDIT:
        u,v = u|(u<<h),v|(v<<h)
        work["copy_word"] += 4*((2*h+63)//64)
        h *= 2
    work["copy_word"] += 2*W
    return (u&LIMIT,v&LIMIT),used


def possible(h,work):
    # A common divisor defines candidate coordinates, never a sign answer.
    widths = set()
    for j in range(1,12):
        g,r = divmod(h,j)
        work["divisors"] += 3
        if not r and g>=57:
            widths.update(range(g,640,g))
            work["divisors"] += 2*(639//g)
    work["divisors"] += len(widths)*(len(widths).bit_length()+1)
    return sorted(widths)


def back(anchors,h,p,work):
    # For a free class, an already forced reading of the other law on
    # a strictly later date induces a one-step possible test of this slot.
    u,v = anchors
    work["back"] += 2*W
    shifted = (u>>h,v>>h) if p>0 else (v>>h,u>>h)
    return fold(shifted,h,p,AUDIT,work)


def agenda(rule,a,b,h,p,k,q,start,work,mode):
    live = LIMIT^((1<<start)-1)
    direct = apply(rule,a,b,work)&live
    work["condition"] += 3*W
    if direct or mode in ("one","rotate","scramble"):
        return direct,1
    # A two-step branch needs an actionable threat for each outcome.
    # Restrict new pivots to cells unknown under both opinions. Only
    # execute this use of the learned rule when no direct date exists.
    free = live&~(a[0]|a[1]|b[0]|b[1])
    work["condition"] += 6*W
    if not free:
        return 0,2
    return free&apply(rule,back(b,h,p,work),back(a,k,q,work),work),2


class Questions:
    def __init__(self,rule,events,law,start,work,mode,level):
        self.pending = defaultdict(list)
        self.work,self.rule,self.mode = work,rule,mode
        self.start = start
        h,p = self.h,self.p = law.h,law.p
        width = events[-1][0]+1
        bits = pack(events,work)
        self.a = a = forecast(bits,h,p,width,work)[0]
        choices = []
        for k in possible(h,work):
            for q in (1,-1):
                if (h,p)==(k,q):
                    continue
                work["rivals"] += 3
                x = forecast(bits,k,q,width,work)
                if x is None:
                    continue
                b,n = x
                hits = len(events)-n
                work["rivals"] += 4
                if mode=="floor" and hits<level:
                    continue
                sites,kind = agenda(rule,a,b,h,p,k,q,start,work,mode)
                if not sites:
                    continue
                if mode=="rotate":
                    # Same number of proposed dates, reflected inside
                    # the available interval. Does not see future signs.
                    right = AUDIT-start
                    s = format(sites>>start,"0"+str(right)+"b")
                    sites = int(s[::-1],2)<<start
                    work["placebo"] += 3*right+2*W
                choices.append((-hits,k,-q,kind,sites,b))
        if mode=="top":
            work["best"] += 3*len(choices)
            choices = [min(choices)] if choices else []
        self.offers = len(choices)
        for score,k,neg,kind,sites,b in choices:
            self.offer(sites,k,-neg,kind,b,-score)

    def offer(self,sites,k,q,kind,b,hits):
        if sites:
            tick = (sites&-sites).bit_length()-1
            self.work["offer"] += 4*W+4
            self.pending[tick].append((sites&(sites-1),k,q,kind,b,hits))

    def answer(self,t,x,trace):
        group = self.pending.pop(t,())
        for sites,k,q,kind,b,hits in group:
            self.work["reply"] += 5
            trace.append([t,k,q,kind,hits,x])
            if not x:
                if self.mode!="once":
                    self.offer(sites,k,q,kind,b,hits)
            elif kind==2:
                # Only charge follow-up appointments implied by this
                # specific answer, using the two original partial words.
                v = (1<<t,0) if x>0 else (0,1<<t)
                left = forecast(v,self.h,self.p,t+1,self.work)[0]
                right = forecast(v,k,q,t+1,self.work)[0]
                more = (apply(self.rule,left,b,self.work)|apply(self.rule,self.a,right,self.work))
                more &= LIMIT^((1<<(t+1))-1)
                self.work["condition"] += 4*W
                require(more!=0,"missing follow-up")
                self.offer(more,k,q,3,b,hits)
        return len(group)
