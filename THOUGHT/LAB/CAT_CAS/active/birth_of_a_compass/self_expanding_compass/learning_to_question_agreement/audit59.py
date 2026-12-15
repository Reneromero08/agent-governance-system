"""Reconstruct observations, nominations, contests and forecasts independently on the sealed records.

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
import sys
from collections import Counter,defaultdict
from math import gcd
from source59 import HERE,PARENT,seal,fetch,pin,require,WINDOW,HORIZON,inspect
from run59 import (worlds,RELAY,SMALL,FIRST,restore,READER,LONG,DOUBLE,THREE,CROSS,QUAD,LIFT,
                   TRI,FIVE,SEVEN,PAIRS,ORBITS)
from nineteenth59 import load
from returns57 import search
from scalar58 import oracle
from divisors54 import truth

TARGET = range(WINDOW,WINDOW+HORIZON)
END = WINDOW-1
GUARD = END-32
HARD = {DOUBLE[1],THREE[1],CROSS[1],QUAD[1],LIFT[1]}
CHANGED = {name for pair in (PAIRS,TRI,FIVE,SEVEN,DOUBLE,THREE,CROSS,QUAD,LIFT,RELAY,SMALL)
           for name in pair}


def replay(note,signs,level,total):
    from bisect import bisect_right
    places = dict(signs)
    visited = {t for t,*_ in note["witness"]}
    choices = []
    for time,left,size,selected in note["scans"]:
        require(size==sum(t<time for t,x in signs),"nomination history")
        answers = search(signs[left:size])
        top = answers[0] if answers and answers[0][0]>=level else None
        require(selected==(top[1] if top else 0),"search")
        if top:
            hits,h,p = top
            require(oracle(signs[left:size],h,p)[0]==hits,"support")
            choices.append([time,h,p,hits,size,left])
    require(choices==note["promoted"],"history")
    starts = [r[0] for r in choices]
    timed = {t for t,n,offers in note["rounds"]}
    total.update(scans=len(note["scans"]),picks=len(choices),rounds=len(timed))
    for t,k,q,kind,score,x in note["contests"]:
        j = bisect_right(starts,t)-1
        require(j>=0 and t in visited and t<GUARD and x==places.get(t,0),"payment")
        when,h,p,_,size,left = choices[j]
        require(when in timed and gcd(h,k)>=57 and (h,p)!=(k,q),"question")
        earlier = signs[left:size]
        a = oracle(earlier,h,p,[t])
        b = oracle(earlier,k,q,[t])
        require(a and b and score==b[0],"rival")
        require(kind==1 and a[1][0]*b[1][0]==-1,"branch or no disagreement")
        total.update(direct=1,blank=int(not x),minority=int(score<level),
                     no_evidence=int(not score),conflict=int(x*b[1][0]==1))
    if note["live"]:
        _,h,p,_,_,left = choices[-1]
        hits,word = oracle(signs[left:],h,p,TARGET)
        require(left==note["cut"] and hits>=level and
                note["remaining"]==h-len(signs[left:])+hits,"last score")
        if all(word):
            return word


def audit(mode):
    _,mask,_,_,_,(delay,*_),_,rules,level,feature,learner,params,key = load()
    bags,tags = restore()
    grade,ref = fetch("results59")
    require(tags==grade["sources"] and key==READER,"archive")
    total,work = Counter(),Counter()
    groups = defaultdict(Counter)
    witnesses = []
    for i,bag in enumerate(bags):
        seed = FIRST+10*i
        schedules = dict(worlds(seed))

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
                require(replay(note,signs,level,total)==given,"different answer")
            else:
                require(entry["rows"]["active"]==entry["rows"]["rollback"],"parent")
            for alt in ("one","cross","hand"):
                change = entry["notes"][alt]["trace"]!=note["trace"]
                total["change_"+alt] += int(change)
            total["inherited_"+status] += int(not note["expanded"])
            if name not in CHANGED and name not in ORBITS[:3]:
                continue
            # Use the unobserved truth only here, after reproducing the decision.
            w,phase = truth(seq)
            missing = sorted({t%w for t in TARGET}-{t%w for t,x in signs})
            bought = {t%w for t,*_ in note["witness"]}
            blank = sum(q in bought for q in missing)
            last = note["promoted"][-1] if note["promoted"] and note["live"] else None
            matches = bool(last and last[1:3]==[w,phase])
            lift = bool(last and w>last[1] and w%last[1]==0 and last[2]**(w//last[1])==phase)
            false = [t for t,x,y in zip(TARGET,given or actual,actual,strict=True) if x!=y]
            blind = [t for t in false if t%w in missing]
            hidden = [t for t in blind if t%w in bought]
            counts = dict(cases=1,early=int(not note["expanded"]),contested=int(bool(note["contests"])),classes=len(missing),only_blanks=blank,complete=int(not missing),
                          matches=int(matches),lift=int(lift),errors=len(false),unsupported=len(blind),
                          blank_error=len(hidden),all_missing=int(bool(false) and blind==false),
                          all_blank=int(bool(false) and hidden==false),full=int(n==640),
                          confirmed=int(bool(last) and note["tests"][-1][1]>=level),
                          reset=int(note["cut"]>0),no_law=int(not last))
            for scope in {name,"periodic","hard" if name in HARD else
                          "relay_pair" if name in RELAY else "small_pair" if name in SMALL else "other"}:
                groups[scope+"/"+status].update(counts)
            if status!="right":
                witnesses.append([i,name,status,w,phase,last,n,missing,blank,false,blind,hidden])
    active = grade["totals"]["all/active"]
    require(total["checked"]==active["n"] and active["work"]==sum(work.values()) and
            total["training"]==active["training"] and total["paid"]==active["paid"] and
            active["exact"]==total["right"] and active["wrong"]==total["wrong"],"bill")
    print("verified",dict(total),"costs",work.most_common(8),flush=True)
    for k in ("periodic/wrong","hard/wrong","hard/abstain","relay_pair/wrong","small_pair/wrong"):
        print(k,dict(groups[k]),flush=True)
    seal("audit59",dict(results=ref,code=[pin(HERE/"audit59.py"),pin(PARENT/"scalar58.py"),
        pin(HERE.parent/"generating_its_own_tests"/"returns57.py"),
        pin(HERE.parent/"learning_when_to_look"/"divisors54.py")],
        totals=total,groups=groups,work=work,witnesses=witnesses),mode)


if __name__=="__main__":
    audit(sys.argv[1])
