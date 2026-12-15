"""Let the first mixed residue trigger a program for buying tests.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from source57 import require,WINDOW
from grow50 import challenge,opening,act,GUARD
from lags54 import Lags
from buyer55 import start_at,nominee
from engine57 import Planner,expand


def controller(delay,share,ms,policy,inst,mode="mix"):
    phase_one = start_at(delay)
    def run(program,terms,observe,cap,level,style,fixed):
        pred,before,receipts = phase_one(program,terms,observe,level)
        if before["live"] or before["used"]!=before["early"]:
            return pred,dict(before,expanded=False,promoted=[],original=[],transitions=[],extended=False)
        require(not pred and program[2]==GUARD,"audit")
        work = Counter(before["work"])
        work["transfer"] += len(receipts)
        lags = Lags(level,work)
        events = []
        bits = [0,0]
        cursor = 0
        for t,x in receipts:
            if x:
                events.append((t,x))
        original = []
        used = early = before["used"]
        ordinal = before["opening"]
        checks = []
        switches = []
        def widen(now):
            expanded = expand(events,family.d,family.p,inst,work)
            switches.append([now,len(events),family.d,family.p,
                             expanded.state()])
            return expanded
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
                    # Deferred updates. No search consumes lag counts between nominations.
                    while cursor<len(events):
                        u,x = events[cursor]
                        lags.add(u,x)
                        bits[int(x<0)] |= 1<<u
                        work["pack"] += 2*(1+u//64)+4
                        cursor += 1
                    family,old = nominee(events,bits,lags,ms,policy,work)
                    changed = False
                    if family:
                        original.append(old)
                        checks.append([t,family.d,family.p,family.alive,len(events)])
                        work["count"] += family.limbs
                        if ((mode=="early" and 2*family.d<=639) or
                            (mode=="mix" and family.mixed is not None)):
                            family = widen(t)
                            require(family.alive,"lost previously consistent law")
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
                events.append((t,x))
                if not audit:
                    changed = True
                if family is not None:
                    family.add(t,x)
                    if mode=="mix" and not isinstance(family,Planner) and family.mixed is not None:
                        family = widen(t)
                    if not family.alive:
                        lags.retire(family.d,family.p)
                        family = None
                    elif not audit and len(events)%32==0:
                        family.forecast()
        forecast = family.forecast() if family else None
        out = [1,[1,*forecast]] if forecast else None
        require(used<cap and (not out or used-early==GUARD),"unpaid audit")
        if family:
            work["conclude"] += 1+family.limbs
        return out,dict(used=used,early=early,opening=ordinal,nonblank=len(events),
            live=family.alive if family else 0,
            remaining=family.d-family.occupied if family else 0,work=dict(work),
            expanded=True,promoted=checks,original=original,start=before["used"],
            transitions=switches,extended=isinstance(family,Planner),
            focus=[a.m for a in family.primary()] if isinstance(family,Planner) else [],
            final=family.state() if isinstance(family,Planner) else [],
            challenges=before["challenges"],confirmed=before["confirmed"])
    return run
