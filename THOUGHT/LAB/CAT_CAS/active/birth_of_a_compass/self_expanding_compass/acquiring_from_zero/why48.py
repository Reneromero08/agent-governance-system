"""How many forecast bits remain genuinely free after these particular readings?

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
from transfer48 import (historical,pick,window,fetch,seal,require,checksum,transform,vote,
                        LONG,PRIMARY,pin,HERE)
from run48 import schedules,FIRST,N,READER,files
from buyer48 import WINDOW
from instrument48 import read
from ninth48 import load
from audit47 import scalar
from grade48 import CORE


def classify(book,entry,learner,params,cap,key,coin):
    # Only the paid observations reconstructed below enter the scalar replay.
    atoms,program = learner
    row,notes,calls,last = read(book,atoms,program,params,cap,"compiled",coin)
    have = entry["notes"][key]
    require(row==entry["rows"][key] and notes["trace"]==have["trace"]
            and len(calls)==have["used"] and len(calls)+1==row[1],"different transcript")
    observed,extra = [],[]
    edits = params[0][1][0][1:]
    for t,a,site,fee in calls:
        x = transform((vote(a,site),(a,1024+site,2048+fee)),edits)
        if not x and atoms and [site,fee]==atoms[0][:2]:
            x = atoms[0][2]*(2*a-33)
            extra.append([t,x])
        if x:
            observed.append((t-WINDOW+1,x))
    require(extra==notes["new"] and len(observed)==have["nonblank"],"sensor")
    if key=="active":
        require(extra==have["new"],"new sign ledger")
    family = scalar(observed)
    holes = [r["cycle"].count(0) for r in family]
    require(len(family)==have["live"] and sum(holes)==have["remaining"],"different set")
    # At 128 steps every free cell occurs. A single hole therefore rules
    # out forced release. Two full laws may disagree on the future.
    def values(p,cycle):
        return tuple(cycle[t%len(cycle)]*p**(t//len(cycle)) for t in range(1,129))
    tables = {values(r["p"],r["cycle"]) for r in family if not r["cycle"].count(0)}
    unique = len(tables)==1 and not any(holes)
    require(unique==bool(row[0]) and (not unique or values(*row[0]) in tables),
            "incorrect certificate")
    missing = min(holes,default=0)
    if unique:
        reason = "forced"
    elif not family:
        reason = "empty"
    elif missing:
        reason = "all_incomplete"
    elif any(holes):
        reason = "partial_rival"
    else:
        reason = "complete_rivals"
    return dict(reason=reason,holes=missing,largest=max(holes,default=0),
                live=len(family),known=len(observed),cost=row[1],new=len(extra),
                widths=[(len(r["cycle"]),r["p"],h) for r,h in zip(family,holes,strict=True)]
                    if not unique else [])


def audit(mode):
    obj,sha = fetch("predict48")
    learner,_,params,ref = load()
    require(obj["controller"]==ref==READER and obj["inputs"]==files(),"prediction drift")
    code,rule,*_ = historical()
    require(len(obj["archive"])==N,"bank")
    totals = defaultdict(Counter)
    gaps = defaultdict(Counter)
    trace = []
    for i,bag in enumerate(obj["archive"]):
        seed = FIRST+10*i
        material = window(seed,code,rule,WINDOW)
        cases = {}
        for name,sides in schedules(seed):
            _,book = pick(material,sides[LONG-WINDOW:LONG])
            cases[name] = {}
            for key,cap in (("active",256),("small",160),("tiny",102),("longer",384)):
                if key!="active" and name not in CORE:
                    continue
                item = classify(book,bag[name],learner,params,cap,key,48200+i)
                cases[name][key] = item
                scopes = [name]+(["core"] if name in CORE else [])+(["primary"] if name in PRIMARY else [])
                for g in scopes:
                    counts = totals[g+"/"+key]
                    counts[item["reason"]] += 1
                    counts.update(known=item["known"],purchases=item["cost"],new=item["new"])
                    if item["reason"]=="all_incomplete":
                        gaps[g+"/"+key][str(item["holes"])] += 1
        trace.append(cases)
        if i%16==15:
            print("scalar",i+1,flush=True)
    for k,v in totals.items():
        if k.startswith(("primary/","core/")):
            print(k,dict(v),"free",dict(gaps[k]))
    seal("disputes48",dict(source=sha,reader=ref,totals=totals,hist=gaps,records=trace,
                           auditor=pin(HERE/"why48.py")),mode)


if __name__=="__main__":
    import sys
    audit(sys.argv[1])
