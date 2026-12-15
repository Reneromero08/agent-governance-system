"""Rebuild every acquired sign and every widened forecast from a scalar table.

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
import sys
from collections import Counter,defaultdict
from source57 import HERE,seal,fetch,pin,require,WINDOW,HORIZON,inspect
from run57 import worlds,FIRST,restore,READER,TRI,FIVE,SEVEN,LONG,DOUBLE,THREE,CROSS,QUAD,LIFT
from seventeenth57 import load
from audit54 import independent
from divisors54 import truth
from scalar57 import possible


def audit(mode):
    inst,spec,_,(delay,_,ms,_),_,rules,_,feature,learner,params,key = load()
    bags,tags = restore()
    grade,ref = fetch("results57")
    require(tags==grade["sources"] and key==READER and inst==(2,0,1,0),"archive")
    totals,work = Counter(),Counter()
    groups = defaultdict(Counter)
    witnesses = []
    targets = range(WINDOW,WINDOW+HORIZON)
    challenge = {DOUBLE[1],THREE[1],CROSS[1],QUAD[1],LIFT[1]}
    for i,bag in enumerate(bags):
        schedules = dict(worlds(FIRST+10*i))
        for name,entry in bag.items():
            signs = inspect(entry,feature,learner,rules,params)
            note = entry["notes"]["active"]
            pred,n,bill,released = entry["rows"]["active"]
            seq = schedules[name][LONG-WINDOW:]
            actual = [2*x-1 for x in seq[WINDOW:]]
            require(note["witness"][0][0]==delay and all(x==2*seq[t]-1 for t,x in signs),"signs")
            work.update(note["work"])
            totals.update(checked=1,signs=len(signs),paid=n,training=bill)
            if pred:
                sign,tape = pred
                cycle = [x*sign**(k%2) for k in range(130//len(tape)+2) for x in tape]
                given = cycle[1:129]
                status = "right" if given==actual else "wrong"
            else:
                given,status = None,"abstain"
            totals[status] += 1
            different = note["trace"]!=entry["notes"]["rollback"]["trace"]
            rows = groups[name+"/"+status]
            rows.update(cases=1,changed=int(different),trigger=int(bool(note["transitions"])),
                        stop=int(n==640))
            for tick,size,d,p,survived in note["transitions"]:
                history = signs[:size]
                require(history and history[-1][0]<=tick and
                        (size==len(signs) or signs[size][0]>=tick),"time")
                sets,_,_ = possible(history,d,p,targets)
                require(sets==survived and independent(history,d,p,(),())[0]==0,"trigger")
                totals.update(checks=1,empty=int(not sets))
            if note["expanded"]:
                if not note["live"]:
                    require(not pred,"empty")
                else:
                    _,d,p,_,_ = note["promoted"][-1]
                    if note["extended"]:
                        sets,answers,answer = possible(signs,d,p,targets)
                        live = len(sets)
                        require(note["final"]==sets and note["focus"]==[a[0] for a in sets],"state")
                        totals.update(unions=1,several=int(live>1),union_release=released,
                                      union_wrong=int(status=="wrong"),several_release=int(live>1 and released))
                        gaps = [g for _,_,g in sets]
                        rows.update(extended=1,several=int(live>1),some_ready=int(0 in gaps),
                                    conflict=int(not any(gaps) and not answer),fewest=min(gaps))
                    else:
                        live,answer = independent(signs,d,p,ms,targets)
                    totals.update(confirmed=1,released=released)
                    require(live==note["live"] and given==answer,"projection")
            if name in challenge:
                # Post-grade attribution uses the shortest exact signed return
                # on the whole sequence, independent of the reader's nomination.
                w,phase = truth(seq)
                missing = sorted({t%w for t in targets}-{t%w for t,x in signs})
                bought = {t%w for t,*_ in note["witness"]}
                blank = sum(q in bought for q in missing)
                gate = note["transitions"][-1][0] if note["transitions"] else None
                last = note["promoted"][-1] if note["promoted"] else None
                can = int(last is not None and w%last[1]==0 and last[2]**(w//last[1])==phase)
                rows.update(classes=len(missing),only_blanks=blank,complete=int(not missing),compatible=can)
                witnesses.append([i,name,status,w,phase,gate,last,n,missing,blank,note.get("final",[])])
    active = grade["totals"]["all/active"]
    require(totals["checked"]==active["n"] and active["work"]==sum(work.values()) and
            totals["training"]==active["training"] and totals["paid"]==active["paid"] and
            active["exact"]==totals["right"] and active["wrong"]==totals["wrong"],"bill")
    print("verified",dict(totals),"costs",work.most_common(9),flush=True)
    seal("audit57",dict(results=ref,code=[pin(HERE/f) for f in ("audit57.py","scalar57.py")]+
        [pin(HERE.parent/"learning_when_to_look"/f) for f in ("divisors54.py","audit54.py")],
        totals=totals,groups=groups,work=work,witnesses=witnesses),mode)


if __name__=="__main__":
    audit(sys.argv[1])
