"""Try to refute the chosen clock. Buy unresolved future slots and reopen on a contradiction.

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
from collections import Counter,defaultdict
from source58 import require,WINDOW
from grow50 import opening,act,GUARD
from buyer55 import start_at
from returns58 import best,TOP,ORIGIN,SIZE
from calendar58 import dates,TARGET,SPAN

AUDIT = WINDOW-1-GUARD


def plan_tests(events,h,start,work,lifts):
    # Each covered target modulo h*m is also covered modulo h*q for q|m.
    # Test the maximal multiples only. A dated event can pay several at once.
    pending = defaultdict(list)
    limit = min(11,TOP//h) if lifts else 1
    widths = {h}
    widths.update(h*m for m in range(limit//2+1,limit+1))
    work["widths"] += 4*limit+3
    for w in sorted(widths):
        seen = {u%w for u,x in events}
        work["agenda"] += 2*len(events)+4
        for t in range(ORIGIN,ORIGIN+min(w,SIZE)):
            work["agenda"] += 3
            if t%w in seen:
                continue
            next_t = start+(t-start)%w
            pending[next_t].append(w)
            work["date"] += 5
    return pending


def controller(delay,plan,mode="full"):
    phase_one = start_at(delay)
    def run(program,terms,observe,cap,level,style,fixed):
        pred,before,receipts = phase_one(program,terms,observe,level)
        if before["live"] or before["early"]!=before["used"]:
            return pred,dict(before,expanded=False,promoted=[],tests=[],cut=0,scans=[])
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
        threshold = 1 if mode=="weak" else level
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
            slots = list(dates(plan)) if mode!="stride" else list(range(0,SPAN,4))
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
            a = best(seq,threshold,work)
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
        if not law and mode!="keep" and used<limit and time<AUDIT:
            cut = len(events)
            pilot()
            law = choose()
        while law and time<AUDIT and used<limit:
            queue = plan_tests(events[cut:],law.h,time,work,mode!="direct")
            work["copy"] += len(events)-cut
            # Each query needs a currently untested class. On a blank, renew
            # each obligation at its own next opportunity.
            for t in range(time,AUDIT):
                work["calendar_ticks"] += 2
                due = queue.pop(t,None)
                if not due:
                    continue
                n = len(events)
                if not check(t,law,len(due)):
                    law = None if mode=="once" else choose()
                    break
                if len(events)==n:
                    for w in due:
                        work["renew"] += 3
                        if t+w<AUDIT:
                            queue[t+w].append(w)
                if used==limit or not queue:
                    break
            else:
                break
            if law is None or used==limit or not queue:
                # A contradiction on the last queued event may create a
                # new period with its own gaps.
                if law and time<AUDIT and used<limit and planned[-1][0]==time:
                    continue
                break
        early = used
        if law:
            for t in range(AUDIT,WINDOW-1):
                if law:
                    if not check(t,law):
                        law = None
                else:
                    explore(t)
            if not law and mode!="once":
                law = choose()
        out = law.output() if law else None
        if out and mode=="validate" and tests[-1][1]<level:
            out = None
        require(used<cap and (not out or used-early==GUARD),"payment")
        return out,dict(used=used,early=early,opening=ordinal,nonblank=len(events),
            live=int(law is not None),remaining=law.h-len(law.seeds) if law else 0,
            work=dict(work),expanded=True,promoted=planned,tests=tests,
            scans=log,cut=cut,initial=initial,start=before["used"],
            challenges=before["challenges"],confirmed=before["confirmed"])
    return run
