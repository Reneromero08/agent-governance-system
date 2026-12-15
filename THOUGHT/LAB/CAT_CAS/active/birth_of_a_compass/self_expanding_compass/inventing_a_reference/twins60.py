"""Build alternative longer clocks for abstentions after a fully observed set of faults.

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
import sys
from source60 import HERE,pin,fetch,seal,inspect,require
from writer60 import load
from run60 import FIRST,worlds,restore,WINDOW,LONG
from scalar58 import oracle
from audit60 import TARGET


def solutions(events,base,widths):
    # Complete every unfilled cell with its apparent value. No use of
    # future tags, true period, fault count or target-only fault prior.
    entries = []
    for h in widths:
        positive = set()
        negative = set()
        for t,x in events:
            (positive if x==base[t] else negative).add(t%h)
        if positive & negative:
            continue
        forecast = tuple(t for t in TARGET if t%h in negative)
        entries.append((h,tuple(sorted(negative)),forecast))
    return entries


def run(mode):
    audit,sha = fetch("audit60")
    *_,rules,level,feature,learner,params,reader = load()
    bags,tags = restore()
    require(fetch("results60")[0]["sources"]==tags,"shards")
    totals = Counter()
    cases = []
    for i,name,state,ref,true_periods,misses in audit["witnesses"]:
        if state!="silent" or set(misses)!={"seen"}:
            continue
        entry = bags[i][name]
        signs = inspect(entry,feature,learner,rules,params)
        origin = dict(worlds(FIRST+10*i))[name][LONG-WINDOW:]
        d,p = ref["base"]
        _,base = oracle([(t,x) for t,x in signs if t<ref["from_tick"]],d,p,range(len(origin)))
        require(all(base),"opening")
        widths = list(range(d*2,640,d))
        bought = [(t,2*origin[t]-1) for t,*_ in entry["notes"]["active"]["witness"]]
        actual = tuple(t for t in TARGET if base[t]!=2*origin[t]-1)
        pair = []
        for key,ev in (("signs",signs),("complete",bought)):
            feasible = solutions(ev,base,widths)
            options = {out for h,neg,out in feasible}
            require(actual in options,"no true host")
            if key=="signs":
                require([h for h,neg,out in feasible]==ref["survivors"] and len(options)>1,"silence")
            links = []
            for h,neg,out in feasible:
                # Two different forecasts suffice as a counterexample.
                if out!=actual and not links:
                    def value(t):
                        return base[t]*(-1 if t%h in neg else 1)
                    require(all(value(t)==x for t,x in ev),"past")
                    require(any(value(t)!=2*origin[t]-1 for t in TARGET),"future")
                    require(all(value(t+h)==p**(h//d%2)*value(t)
                                for t in range(len(origin)-h)),"extension")
                    links = [h,neg,out]
            best = min(len(neg) for h,neg,out in feasible)
            lean = {out for h,neg,out in feasible if len(neg)==best}
            if len(lean)==1:
                totals[key+"_sparse_unique"] += 1
                totals[key+"_sparse_right"] += int(actual in lean)
            totals[key+"_conflict"] += int(bool(links))
            totals[key+"_options"] += len(options)
            pair.append([len(options),links])
        totals["cases"] += 1
        cases.append([i,name,d,p,actual,true_periods,pair])
    require(totals["cases"]==totals["signs_conflict"]==58,"case selection")
    print("ambiguous",dict(totals),cases[0],flush=True)
    seal("twins60",dict(reader=reader,audit=sha,code=[pin(HERE/"twins60.py"),pin(HERE/"audit60.py")],
                          totals=totals,cases=cases),mode)


if __name__=="__main__":
    run(sys.argv[1])
