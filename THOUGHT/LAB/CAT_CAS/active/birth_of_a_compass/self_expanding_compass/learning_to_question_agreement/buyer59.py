"""Interleave questions generated from a learned program with the coverage agenda.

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
from collections import Counter
from source59 import require,WINDOW
from ask59 import Questions
from buyer58 import plan_tests
from grow50 import opening,act,GUARD
from buyer55 import start_at
from returns58 import best
from calendar58 import dates

AUDIT = WINDOW-1-GUARD


def controller(delay,plan,rule,mode="full"):
    phase_one = start_at(delay)
    def run(program,terms,observe,cap,level,style,fixed):
        pred,before,receipts = phase_one(program,terms,observe,level)
        if before["live"] or before["early"]!=before["used"]:
            return pred,dict(before,expanded=False,promoted=[],tests=[],cut=0,scans=[],contests=[],rounds=[])
        require(not pred and program[2]==GUARD,"audit")
        work = Counter(before["work"])
        events = [(t,x) for t,x in receipts if x]
        work["transfer"] += len(receipts)
        used = before["used"]
        ordinal = before["opening"]
        limit = cap-1-GUARD
        time = receipts[-1][0]+1
        visits = Counter()
        planned = []
        tests = []
        log = []
        contests,rounds = [],[]
        cut = 0
        def buy(t,arm):
            nonlocal used,time
            x = observe(t,arm)
            used += 1
            time = t+1
            if x:
                events.append((t,x))
            return x
        def explore(t):
            nonlocal ordinal
            arm = opening(ordinal,program[3])
            ordinal += 1
            work["circuit"] += 2*len(program[3])+1
            return buy(t,arm)
        def pilot():
            start = time
            slots = list(dates(plan))
            work["calendar"] += 4*32+3*len(slots)
            n = min(len(slots),max(0,limit-used))
            # If the budget is small, distribute it across the same support.
            for i in range(n):
                t = start+slots[i*len(slots)//n]
                work["calendar"] += 6
                if t>=AUDIT:
                    break
                explore(t)
        def choose():
            seq = events[cut:]
            work["copy"] += len(seq)
            a = best(seq,level,work)
            log.append([time,cut,len(events),a.h if a else 0])
            if a:
                planned.append([time,a.h,a.p,a.hits,len(events),cut])
                tests.append([0,0,0,0])
            return a
        def check(t,law,multi=0):
            guess = law.value(t)
            q,j = divmod(t,law.h)
            key = law.h,law.p,j
            if guess:
                # Audit with the parent's arm. During active tests choose the
                # predicted orientation so a contrary sign faces the other arm.
                arm = 16+int(guess<0 if t>=AUDIT or mode=="reverse" else guess>0)
                work["audit"] += 4
                tests[-1][0] += 1
            else:
                arm = act(terms,law.p,q,visits[key])
                work["action"] += 5+2*len(terms)
            visits[key] += 1
            work["lookup"] += 7
            x = buy(t,arm)
            if x:
                if multi>1:
                    tests[-1][3] += 1
                if guess:
                    tests[-1][1 if x==guess else 2] += 1
                return law.observe(t,x)
            return True
        pilot()
        initial = used
        law = choose()
        # After a nonstationary or weak prefix, give the same procedure
        # one fresh chance. Reset only after a failed global scan.
        if not law and used<limit and time<AUDIT:
            cut = len(events)
            pilot()
            law = choose()
        while law and time<AUDIT and used<limit:
            queue = plan_tests(events[cut:],law.h,time,work,mode!="bare")
            questions = Questions(rule,events[cut:],law,time,work,mode,level)
            rounds.append([time,len(events),questions.offers])
            work["copy"] += 2*(len(events)-cut)
            contradicted = False
            for t in range(time,AUDIT):
                work["calendar_ticks"] += 3
                if used>=limit or not (queue or questions.pending):
                    break
                due = queue.pop(t,())
                if not due and t not in questions.pending:
                    continue
                n = len(events)
                ok = check(t,law,len(due))
                x = 0 if len(events)==n else events[-1][1]
                questions.answer(t,x,contests)
                if not ok:
                    contradicted = True
                    break
                if not x:
                    for w in due:
                        work["renew"] += 3
                        if t+w<AUDIT:
                            queue[t+w].append(w)
            if not contradicted:
                break
            law = choose() if mode!="frozen" else None
        early = used
        if law:
            for t in range(AUDIT,WINDOW-1):
                if law:
                    if not check(t,law):
                        law = None
                else:
                    explore(t)
            if not law and mode!="frozen":
                law = choose()
        out = law.output() if law else None
        require(used<cap and (not out or used-early==GUARD),"payment")
        return out,dict(used=used,early=early,opening=ordinal,nonblank=len(events),
            live=int(law is not None),remaining=law.h-len(law.seeds) if law else 0,
            work=dict(work),expanded=True,promoted=planned,tests=tests,
            scans=log,contests=contests,rounds=rounds,cut=cut,initial=initial,start=before["used"],
            challenges=before["challenges"],confirmed=before["confirmed"])
    return run
