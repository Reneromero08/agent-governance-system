"""Reconstruct purchases, clocks, tests, resets and forecasts independently on the sealed records.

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
import sys
from collections import Counter,defaultdict
from math import gcd
from source58 import HERE,PARENT,seal,fetch,pin,require,WINDOW,HORIZON,inspect
from run58 import (worlds,fractions,FIRST,restore,READER,LONG,DOUBLE,THREE,CROSS,QUAD,LIFT,
                   TRI,FIVE,SEVEN,PAIRS,ORBITS)
from eighteenth58 import load
from returns57 import search
from scalar58 import oracle
from divisors54 import truth

TARGET = range(WINDOW,WINDOW+HORIZON)
END = WINDOW-1
GUARD = END-32
LAST = 640-33
HARD = {DOUBLE[1],THREE[1],CROSS[1],QUAD[1],LIFT[1]}
CHANGED = {name for pair in (PAIRS,TRI,FIVE,SEVEN,DOUBLE,THREE,CROSS,QUAD,LIFT)
           for name in pair}


def replay(note,signs,mask,level,total):
    # Use the old exhaustive distance table for nominations. Verify the
    # projection by literal comparison to the first sign in each class.
    trail = note["witness"]
    signal = dict(signs)
    cursor = note["start"]
    seen = [(t,signal[t]) for t,*_ in trail[:cursor] if t in signal]
    log,choices,tests = [],[],[]
    left = 0
    def now():
        return trail[cursor-1][0]+1
    def take(t):
        nonlocal cursor
        require(cursor<len(trail) and t==trail[cursor][0],"wrong date")
        cursor += 1
        x = signal.get(t,0)
        if x:
            seen.append((t,x))
        return x
    def pilot():
        start = now()
        slots = [t for t in range(768) if mask>>(t//24)&1]
        n = min(len(slots),LAST-cursor)
        for i in range(n):
            k = start+slots[i*192//n]
            if k>=GUARD:
                break
            take(k)
    def scan():
        candidates = search(seen[left:])
        top = candidates[0] if candidates and candidates[0][0]>=level else None
        log.append([now(),left,len(seen),top[1] if top else 0])
        if top:
            g,h,p = top
            require(oracle(seen[left:],h,p)[0]==g,"savings")
            choices.append([now(),h,p,g,len(seen),left])
            tests.append([0,0,0,0])
        return top
    pilot()
    require(cursor==note["initial"],"calendar length")
    law = scan()
    if not law and now()<GUARD and cursor<LAST:
        left = len(seen)
        pilot()
        law = scan()
    def probe(t,overlap):
        prev = first.get(t%h)
        if prev:
            u,z = prev
            required = z*p**((t-u)//h)
            arm = 16+int(required>0 if t<GUARD else required<0)
            require(trail[cursor][1]==arm,"orientation")
            tests[-1][0] += 1
        x = take(t)
        if x:
            tests[-1][3] += int(overlap)
            if prev:
                tests[-1][1 if required==x else 2] += 1
                return required==x
            first[t%h] = t,x
        return True
    # Do not use the buyer's queue. At every date, ask whether a sign
    # would resolve any currently unknown target class.
    while law:
        _,h,p = law
        first = {}
        for u,z in seen[left:]:
            first.setdefault(u%h,(u,z))
        multiples = range(1,min(11,639//h)+1)
        free = {h*q:{t%(h*q) for t in TARGET}-{u%(h*q) for u,z in seen[left:]}
                for q in multiples if q==1 or 2*q>multiples[-1]}
        again = False
        for t in range(now(),GUARD):
            if cursor==LAST or not any(free.values()):
                break
            widths = [w for w in free if t%w in free[w]]
            if widths:
                if not probe(t,len(widths)>1):
                    again = True
                    break
                if t in signal:
                    for w in widths:
                        free[w].remove(t%w)
        if not again:
            break
        law = scan()
    require(cursor==note["early"],"test length")
    if law:
        for t in range(GUARD,END):
            if law:
                if not probe(t,False):
                    law = None
            else:
                take(t)
        if not law:
            law = scan()
    require(seen==signs and cursor==len(trail) and left==note["cut"],"payments")
    require(log==note["scans"] and choices==note["promoted"] and tests==note["tests"],"trajectory")
    require(bool(law)==bool(note["live"]),"last nomination")
    total.update(scans=len(log),choices=len(choices),resets=int(left>0),
                 challenges=sum(x[0] for x in tests),hits=sum(x[1] for x in tests),
                 losses=sum(x[2] for x in tests),shared=sum(x[3] for x in tests))
    if law:
        _,h,p = law
        hits,word = oracle(seen[left:],h,p,TARGET)
        require(hits>=level and note["remaining"]==h-len(seen[left:])+hits,"last score")
        if all(word):
            return word


def arithmetic(seq,z,m,h,p):
    require(gcd(z,m)==1 and m%2 and pow(2,h,m)==p%m and all(
        pow(2,j,m) not in (1,m-1) for j in range(1,h)),"minimal signed period")
    require(all(bit==int(2*(z*pow(2,LONG-WINDOW+t,m)%m)>=m)
                for t,bit in enumerate(seq)),"wrong expansion")


def audit(mode):
    mask,_,_,_,(delay,*_),_,rules,level,feature,learner,params,key = load()
    bags,tags = restore()
    grade,ref = fetch("results58")
    require(tags==grade["sources"] and key==READER,"archive")
    total,work = Counter(),Counter()
    groups = defaultdict(Counter)
    witnesses = []
    for i,bag in enumerate(bags):
        seed = FIRST+10*i
        schedules = dict(worlds(seed))
        fr = {name:(z,m,h,p) for name,z,m,h,p in fractions(seed)}
        for name,entry in bag.items():
            signs = inspect(entry,feature,learner,rules,params)
            note = entry["notes"]["active"]
            pred,n,bill,released = entry["rows"]["active"]
            seq = schedules[name][LONG-WINDOW:]
            actual = [2*x-1 for x in seq[WINDOW:]]
            require(note["witness"][0][0]==delay and all(x==2*seq[t]-1 for t,x in signs),"signs")
            work.update(note["work"])
            total.update(checked=1,signs=len(signs),paid=n,training=bill)
            given = None
            if pred:
                sign,tape = pred
                given = [tape[t%len(tape)]*sign**(t//len(tape)%2) for t in range(1,129)]
            status = ("right" if given==actual else "wrong") if given else "abstain"
            total[status] += 1
            if note["expanded"]:
                total["expanded"] += 1
                require(replay(note,signs,mask,level,total)==given,"different answer")
                validate = pred if pred and note["tests"][-1][1]>=level else None
                require(entry["rows"]["validate"][0]==validate,"validation")
            else:
                require(entry["rows"]["active"]==entry["rows"]["rollback"],"parent")
            if name in fr:
                arithmetic(seq,*fr[name])
                total["fractions"] += 1
            if name not in CHANGED and name not in ORBITS[:3]:
                continue
            # Use the unobserved truth only here, after reproducing the decision.
            w,phase = truth(seq)
            if name in fr:
                require((w,phase)==fr[name][2:],"return")
            missing = sorted({t%w for t in TARGET}-{t%w for t,x in signs})
            bought = {t%w for t,*_ in note["witness"]}
            blank = sum(q in bought for q in missing)
            last = note["promoted"][-1] if note["promoted"] and note["live"] else None
            matches = bool(last and last[1:3]==[w,phase])
            lift = bool(last and w>last[1] and w%last[1]==0 and last[2]**(w//last[1])==phase)
            false = [t for t,x,y in zip(TARGET,given or actual,actual,strict=True) if x!=y]
            blind = [t for t in false if t%w in missing]
            hidden = [t for t in blind if t%w in bought]
            counts = dict(cases=1,classes=len(missing),only_blanks=blank,complete=int(not missing),
                          matches=int(matches),lift=int(lift),errors=len(false),unsupported=len(blind),
                          blank_error=len(hidden),all_missing=int(bool(false) and blind==false),
                          all_blank=int(bool(false) and hidden==false),full=int(n==640),
                          confirmed=int(bool(last) and note["tests"][-1][1]>=level),
                          reset=int(note["cut"]>0),no_law=int(not last))
            for scope in {name,"periodic","hard" if name in HARD else "other"}:
                groups[scope+"/"+status].update(counts)
            if status!="right":
                witnesses.append([i,name,status,w,phase,last,n,missing,blank,false,blind,hidden])
    active = grade["totals"]["all/active"]
    require(total["checked"]==active["n"] and active["work"]==sum(work.values()) and
            total["training"]==active["training"] and total["paid"]==active["paid"] and
            active["exact"]==total["right"] and active["wrong"]==total["wrong"],"bill")
    print("verified",dict(total),"costs",work.most_common(8),flush=True)
    for k in ("periodic/wrong","hard/wrong","hard/abstain","hard/right"):
        print(k,dict(groups[k]),flush=True)
    seal("audit58",dict(results=ref,code=[pin(HERE/f) for f in ("audit58.py","scalar58.py")]+
        [pin(PARENT/"returns57.py"),pin(HERE.parent/"learning_when_to_look"/"divisors54.py")],
        totals=total,groups=groups,work=work,witnesses=witnesses),mode)


if __name__=="__main__":
    audit(sys.argv[1])
