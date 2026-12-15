"""Expose hidden extensions before the inherited short clock can stop.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
from collections import Counter
from random import Random
from types import FunctionType
from source60 import require
from schedule60 import threshold,opportunities,ladder,FUTURE,END,SIZE,LIMIT as WIDTH
from grow50 import query,update,agree,opening,act,OLD_CAP,GUARD,LIMIT
from buyer59 import controller as prior


def challenge(program,terms,observe,level,skip,cap,policy,mode):
    """Original opening. Once settled, actively question filled cells while time remains."""
    threshold,delay,tail,masks = program
    require(tail==GUARD,"audit length")
    span = FUTURE-1-skip
    family = [dict(p=p,cycle=[0]*d,holes=d) for d in range(1,LIMIT+1) for p in (1,-1)]
    work = Counter(timer=FUTURE-1,init=2*sum(range(1,LIMIT+1))+4*LIMIT)
    visits = Counter()
    evidence = []
    early = ordinal = confirmations = tests = 0
    settled = False
    for audit in (False,True):
        if audit and settled and family:
            proposal = agree(family,span,work)
            if proposal:
                return extend(proposal,evidence,observe,cap,policy,mode,work,ordinal,tests,confirmations)
        ticks = range(span-tail,span) if audit else range(span-tail)
        for t in ticks:
            if not family or (not audit and (early>=OLD_CAP-tail-1 or confirmations>=level)):
                break
            split,r,y = query(family,t,work)
            if not audit and not split and not settled:
                continue
            d = len(r["cycle"])
            q,j = divmod(t,d)
            key = (d,r["p"],j)
            if not split:
                arm = 16+int(y<0)
                work["audit"] += 3
            elif len(family)>threshold:
                arm = opening(ordinal,masks)
                work["circuit"] += 2*len(masks)+1
                ordinal += 1
            else:
                arm = act(terms,r["p"],q,visits[key])
                work["action"] += 5+2*len(terms)
            visits[key] += 1
            work["lookup"] += 4
            x = observe(skip+t,arm)
            evidence.append((skip+t,x))
            early += int(not audit)
            if not audit and settled:
                tests += 1
                confirmations += int(bool(x))
                work["challenge"] += 3
            if x:
                family = update(family,t,x,work)
                if not audit and family and not settled:
                    settled = bool(agree(family,span,work))
    pred = agree(family,span,work)
    return pred,dict(used=len(evidence),early=early,opening=ordinal,
        nonblank=sum(bool(x) for t,x in evidence),live=len(family),
        remaining=sum(r["holes"] for r in family),work=dict(work),
        challenges=tests,confirmed=confirmations),evidence


def correct(h,events,work):
    # Residuals relative to the apparent short clock. A longer clock
    # gives each residue a stable sign relative to this reference.
    row = {}
    for t,x in events:
        work["resolve"] += 3
        if row.setdefault(t%h,x)!=x:
            return None
    return row


def extend(pred,evidence,observe,cap,code,mode,work,ordinal,tests,confirmations):
    p,tape = pred
    d = len(tape)
    def value(t):
        q,j = divmod(t-(FUTURE-1),d)
        return tape[j]*p**(q%2)
    history = [(t,1) for t,x in evidence if x]
    require(all(x==value(t) for t,x in evidence if x),"provisional")
    work["validate"] += 6*len(evidence)
    start = evidence[-1][0]+1
    count = len(evidence)
    limit = cap-1-GUARD
    available = limit-count
    require(available>=0 and start<=END,"cap")
    def buy(t,audit=False):
        y = value(t)
        if mode=="reverse" or audit:
            y = -y
        x = observe(t,16+int(y>0))
        work["buy"] += 10
        evidence.append((t,x))
        if x:
            z = x*value(t)
            history.append((t,z))
            return z
        return 0
    exposure = 0
    live = 0
    surprise = None
    if mode in ("uniform","late","early","block"):
        n = min(available,END-start)
        if mode=="uniform":
            sites = sorted(Random(600011+d).sample(range(start,END),n))
            work["placebo"] += n*(2+n.bit_length())
        elif mode=="block":
            # A contiguous uninterrupted block covers every target
            # class once n >= (max_width + SIZE - d) / 2. For h<=n
            # all residues occur. Otherwise the first earlier copy
            # of the entire target fits in this block.
            bottom = max(start,min(FUTURE-(WIDTH//d)*d,END-n))
            sites = range(bottom,bottom+n)
            work["placebo"] += n+6
        else:
            sites = range(start,start+n) if mode=="early" else range(END-n,END)
            work["placebo"] += n
        for t in sites:
            if buy(t)<0:
                surprise = t
                break
    else:
        periods = ladder(d)
        rows,live = opportunities(start,periods,[t for t,x in history],work)
        work["init2"] += len(periods)+len(history)+live
        covered = bytearray(live)
        for i,sites in enumerate(rows):
            if len(evidence)>=limit:
                break
            work["evaluate"] += 2+len(sites)*2
            if not sites:
                continue
            gain = sum(1-covered[j] for j in sites)
            work["evaluate"] += 8
            if gain and gain*16>=threshold(code,i,len(rows),len(periods)):
                z = buy(i+start)
                if z<0:
                    surprise = i+start
                    break
                if z or mode=="dry":
                    work["paint"] += len(sites)+1
                    exposure += gain
                    for j in sites:
                        covered[j] = 1

    # Following a surprise, test imminent repetitions of the measured
    # deviation and cover unknown target slots on surviving periods.
    period_set = {}
    first = len(evidence)
    if surprise is not None and mode!="stop":
        for w in range(2*d,WIDTH+1,d):
            c = correct(w,history,work)
            if c is not None:
                period_set[w] = c
        for t in range(surprise+1,END):
            if len(evidence)>=limit or not period_set:
                break
            need = False
            for w,c in period_set.items():
                work["resolve"] += 5
                residue = t%w
                y = c.get(residue)
                if (y==-1 and len(period_set)>1) or (not y and (t-FUTURE)%w<SIZE):
                    need = True
                    break
            if need:
                z = buy(t)
                if z:
                    work["resolve"] += 4*len(period_set)
                    period_set = {w:c for w,c in period_set.items() if c.setdefault(t%w,z)==z}
    early = len(evidence)
    for t in range(END,FUTURE-1):
        z = buy(t,True)
        if z<0 and surprise is None:
            surprise = t
        if z and period_set:
            work["resolve"] += 4*len(period_set)
            period_set = {w:c for w,c in period_set.items() if c.setdefault(t%w,z)==z}
    require(len(evidence)<cap and len(evidence)==early+GUARD,"final payment")
    # Unmeasured deviations default to zero. Disagreement across
    # surviving residual laws blocks any release after a contradiction.
    if surprise is None:
        out = pred
    else:
        output = set()
        for w,c in period_set.items():
            work["forecast"] += 11*SIZE
            output.add(tuple(value(t)*c.get(t%w,1) for t in range(FUTURE,FUTURE+SIZE)))
        out = [1,[1,*next(iter(output))]] if len(output)==1 else None
    audit = dict(base=[d,p],from_tick=start,opening_count=count,asked=first-count,
                 follow=early-first,surprise=surprise,live=live,covered=exposure,
                 survivors=sorted(period_set))
    return out,dict(used=len(evidence),early=early,opening=ordinal,
        nonblank=len(history),live=1 if surprise is None else len(period_set),
        remaining=live-exposure,work=dict(work),challenges=tests,confirmed=confirmations,
        reference=audit),evidence


def controller(delay,plan,rule,code,mode="learned"):
    def start(skip):
        def phase(program,terms,observe,level):
            return challenge(program,terms,observe,level,skip,budget,code,mode)
        return phase
    factory = FunctionType(prior.__code__,dict(prior.__globals__,start_at=start))
    run = factory(delay,plan,rule,"one" if mode=="direct" else "full")
    budget = 256 if mode=="short" else 640
    return run
