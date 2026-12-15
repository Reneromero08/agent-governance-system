"""A provisional signed base and its exceptional copies. Reopen search when contradicted.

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
from types import FunctionType
from source54 import require,WINDOW
from grow50 import challenge,opening,act,GUARD
from family54 import Buyer
from lags54 import Lags
from induct53 import costs


def start_at(delay):
    return FunctionType(challenge.__code__,dict(challenge.__globals__,STARTS=(delay,)*4))


def timed(prior,delay):
    """Move only the old policy's initial date. The old absolute clock stays intact."""
    return FunctionType(prior.__code__,dict(prior.__globals__,challenge=start_at(delay)))


def nominate(events,packed,lags,ms,work):
    for d,p in lags.nominations():
        # A single perturbation can contradict itself in only one base residue.
        _,options = costs(packed,d,work)
        if dict(options)[p]>1:
            lags.retire(d,p)
            continue
        family = Buyer(d,p,tuple(m for m in ms if m*d<=639),work)
        for t,x in events:
            if not family.add(t,x):
                lags.retire(d,p)
                break
        else:
            return family
    return None


def controller(delay,share,ms):
    phase_one = start_at(delay)
    def run(program,terms,observe,cap,level,style,fixed):
        pred,before,receipts = phase_one(program,terms,observe,level)
        if before["live"] or before["used"]!=before["early"]:
            return pred,dict(before,expanded=False,promoted=[])
        require(not pred and program[2]==GUARD,"audit")
        work = Counter(before["work"])
        work["transfer"] += len(receipts)
        lags = Lags(level,work)
        events = []
        bits = [0,0]
        def remember(t,x):
            events.append((t,x))
            lags.add(t,x)
            bits[int(x<0)] |= 1<<t
            work["pack"] += 2*(1+t//64)+2
        for t,x in receipts:
            if x:
                remember(t,x)
        used = early = before["used"]
        ordinal = before["opening"]
        checks = []
        visits = Counter()
        changed = True
        family = None
        end = WINDOW-1
        for audit in (False,True):
            ticks = range(end-GUARD,end) if audit else range(receipts[-1][0]+1,end-GUARD)
            for t in ticks:
                if not audit and used>=cap-1-GUARD:
                    break
                if family is None and not audit and changed:
                    family = nominate(events,bits,lags,ms,work)
                    changed = False
                    if family:
                        checks.append([t,family.d,family.p,family.alive.bit_count(),len(events)])
                        work["count"] += family.limbs
                if family is None:
                    if audit:
                        break
                    arm = opening(ordinal,program[3])
                    ordinal += 1
                    work["circuit"] += 2*len(program[3])+1
                else:
                    if not audit:
                        if family.locked:
                            break
                        cutoff = (checks[-1][0]+end-GUARD)//2
                        work["timing"] += 3
                        if not family.query(t,share if t<cutoff else 1):
                            continue
                    q,j = divmod(t,family.d)
                    key = family.d,family.p,j
                    val = family.value(t) if audit else 0
                    if val:
                        arm = 16+int(val<0)
                        work["audit"] += 3
                    else:
                        arm = act(terms,family.p,q,visits[key])
                        work["action"] += 5+2*len(terms)
                    visits[key] += 1
                    work["lookup"] += 4
                x = observe(t,arm)
                used += 1
                early += int(not audit)
                if not x:
                    continue
                if audit:
                    events.append((t,x))
                else:
                    remember(t,x)
                    changed = True
                if family is not None:
                    if not family.add(t,x):
                        lags.retire(family.d,family.p)
                        family = None
                    elif not audit and len(events)%32==0:
                        family.forecast()
        forecast = family.forecast() if family else None
        out = [1,[1,*forecast]] if forecast else None
        require(used<cap and (not out or used-early==GUARD),"unpaid audit")
        if family:
            work["conclude"] += family.d+family.limbs
        return out,dict(used=used,early=early,opening=ordinal,nonblank=len(events),
            live=family.alive.bit_count() if family else 0,
            remaining=family.base.count(None) if family else 0,work=dict(work),
            expanded=True,promoted=checks,start=before["used"],
            challenges=before["challenges"],confirmed=before["confirmed"])
    return run
