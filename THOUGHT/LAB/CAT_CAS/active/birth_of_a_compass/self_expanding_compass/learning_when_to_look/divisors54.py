"""Post-grade test. Could smaller explanations have been present at nomination time?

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
import sys
from collections import Counter,defaultdict
from source54 import HERE,pin,require,fetch,seal,inspect,WINDOW,HORIZON
from run54 import worlds,FIRST,restore,PAIRS,TRI,FIVE,SEVEN,LONG,READER
from fourteenth54 import load
from audit54 import independent


def smaller(d,p):
    for k in range(57,d+1):
        if d%k==0:
            for q in (1,-1):
                if q**(d//k)==p:
                    yield k,q


def truth(plain):
    # Unchanged companion only, after all scores have been committed to the packet.
    for d in range(1,640):
        for p in (1,-1):
            if all(plain[t+d]==(plain[t]^int(p<0)) for t in range(len(plain)-d)):
                return d,p
    raise ValueError("base")


def diagnose(mode):
    (delay,share,ms,joint),_,rules,level,feature,learner,params,key = load()
    bags,tags = restore()
    result,sha = fetch("results54")
    require(key==READER and tags==result["sources"],"foreign scores")
    counts = defaultdict(Counter)
    witnesses = []
    work = Counter()
    for i,bag in enumerate(bags):
        schedules = dict(worlds(FIRST+10*i))
        for pair in (PAIRS,TRI,FIVE,SEVEN):
            for name in pair:
                row = bag[name]
                note = row["notes"]["active"]
                if not note["promoted"]:
                    continue
                first,d,p,before,n = note["promoted"][-1]
                events = inspect(row,feature,learner,rules,params)
                history = [(t,x) for t,x in events if t<first]
                require(len(history)==n,"chronology")
                pick = None
                for k,q in smaller(d,p):
                    live,_ = independent(history,k,q,ms,())
                    work["replayed_widths"] += 1
                    if live:
                        pick = k,q
                        break
                require(pick is not None,"no family")
                after = independent(events,*pick,ms,range(WINDOW,WINDOW+HORIZON))
                companion = truth(schedules[pair[0]][LONG-WINDOW:])
                target = [2*x-1 for x in schedules[name][LONG:]]
                table = row["rows"]["active"][0]
                failed = table and table[1][1:]!=target
                status = "wrong" if failed else ("right" if table else "refused")
                label = ("held_" if pair==SEVEN else "learned_")+status
                counts[label].update(n=1,base=int((d,p)==companion),alias=int(companion in
                    set(smaller(d,p)) and companion!=(d,p)),smaller=int(pick!=(d,p)),
                    found=int(pick==companion),dead=int(after[0]==0),forced=int(after[1] is not None),
                    right=int(after[1]==target))
                if failed:
                    direct = sum((t+companion[0],x*companion[1]) in set(history) for t,x in history)
                    counts[label]["below"] += int(direct<level)
                    witnesses.append([i,name,d,p,pick,companion,direct,n,first])
    print("divisor test",dict(counts),work,flush=True)
    seal("divisors54",dict(score=sha,code=pin(HERE/"divisors54.py"),counts=counts,work=work,
                        failures=witnesses),mode)


if __name__=="__main__":
    diagnose(sys.argv[1])
