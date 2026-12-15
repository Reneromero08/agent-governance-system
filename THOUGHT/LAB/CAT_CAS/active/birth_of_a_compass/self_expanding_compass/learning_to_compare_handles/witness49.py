"""Post-grade audit of all active bills, probes and complete sets of possible futures.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader, charged comparisons and forced signs on paid histories
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run49.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a measurement for the holes in the inherited sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
from random import Random
import sys
from bridge49 import require,seal,fetch,checksum,vote,transform,LONG,HERE,pin
from run49 import FIRST,N,READER,files,schedules
from tenth49 import load
from audit47 import scalar,expand
from grade48 import CORE
from buyer48 import WINDOW
from sessions39 import session


def diagnostic(note,row,atoms,edits,feature,jobs,sides):
    trail,last = note["witness"],note["last"]
    require(checksum([trail,last])==note["trace"] and row[1]==len(trail)+1,"trace")
    calls = []
    additions = []
    stats = Counter()
    i,j,sign = feature
    prev = -1
    for t,a,s,f,asked,v,c in trail:
        require(prev<t<WINDOW-1 and a in (16,17),"timestamp")
        prev = t
        x = transform((vote(a,s),(a,1024+s,2048+f)),edits)
        for site,fee,direction in atoms:
            if (s,f)==(site,fee) and x==0:
                x = direction*(2*a-33)
        require(asked==int(not x) and c==2*asked,"trigger")
        if asked:
            # External check only. Use direct value equality in the hidden row.
            source = jobs[t][0]
            bit = sides[LONG-WINDOW+t]
            h = source[::-1] if bit else source
            expected = int(h[i]==h[j])-int(h[-1-i]==h[-1-j])
            require(expected==v,"unfaithful contrast")
            stats["attempts"] += 1
            if v:
                x = sign*v
                additions.append([t,x])
            else:
                stats["silent"] += 1
                stats["distinct"] += int(len(set(h))==len(h))
                # Is any other reflected equality contrast nonzero?
                stats["other"] += int(any((h[u]==h[w])!=(h[-1-u]==h[-1-w])
                    for u in range(len(h)) for w in range(u)))
        else:
            require(v==0,"unpaid contrast")
        if x:
            stats["bad"] += int(x!=2*sides[LONG-WINDOW+t]-1)
            calls.append((t-WINDOW+1,x))
    a = stats["attempts"]
    require((additions,len(calls),a)==(note["new"],note["nonblank"],note["probes"]),"signals")
    require([note["work"][k] for k in ("contrast","handle_reads","equalities")]==[4*a,4*a,2*a],
            "comparison price")
    controls = (2+len(edits)+3*len(atoms))*len(trail)
    bill = (sum(r[3] for r in trail)+last+controls+sum(note["work"].values())+
            sum(x[1]!=y[1] for x,y in zip(trail,trail[1:])))
    require(row[2]==bill,"bill")
    family = scalar(calls)
    holes = [r["cycle"].count(0) for r in family]
    require(len(family)==note["live"] and sum(holes)==note["remaining"],"wrong survivors")
    # Every blank cell occurs by the 56th forecast.
    def future(r):
        return tuple(expand(r,t) for t in range(1,129))
    tables = {future(r) for r in family if 0 not in r["cycle"]}
    forced = len(tables)==1 and not any(holes)
    require(bool(row[0])==forced,"release")
    if forced:
        pred = future(dict(p=row[0][0],cycle=row[0][1]))
        require(pred in tables,"forecast")
        stats["wrong_ticks"] += sum(p!=2*y-1 for p,y in zip(pred,sides[LONG:],strict=True))
        status = "forced"
    else:
        status = ("empty" if not family else "all_incomplete" if min(holes) else
                  "partial_rival" if any(holes) else "complete_rivals")
    info = [[len(r["cycle"]),r["p"],[i for i,v in enumerate(r["cycle"]) if v==0]]
            for r in family] if not forced else []
    stats.update({status:1},paid=row[1],added=len(additions),streams=1)
    return stats,info


def audit(mode):
    data,ref = fetch("predict49")
    report,tag = fetch("results49")
    feature,(atoms,_),_,params,reader = load()
    require(reader==READER==data["reader"] and ref==report["source"] and data["inputs"]==files(),"drift")
    totals = defaultdict(Counter)
    by_size = defaultdict(Counter)
    gaps = []
    for index,bag in enumerate(data["archive"]):
        seed = FIRST+10*index
        rng = Random(seed)
        rng.choice(("front","back"))
        size = rng.randint(7,11)
        by_size[size].update(report["by_bag"]["core"][index])
        by_size[size].update(bags=1)
        jobs = list(session("front",seed,LONG,7,11))[-WINDOW:]
        for name,sides in schedules(seed):
            e = bag[name]
            note,row = e["notes"]["active"],e["rows"]["active"]
            stats,info = diagnostic(note,row,atoms,params[0][1][0][1:],feature,jobs,sides)
            require(row==e["rows"]["manual"] and note["trace"]==e["notes"]["manual"]["trace"],
                    "manual discrepancy")
            totals["all"].update(stats)
            totals[name].update(stats)
            if name in CORE:
                by_size[size].update(stats)
                totals["core"].update(stats)
            if stats["wrong_ticks"] or (name in CORE and not row[0]):
                gaps.append([index,name,stats,info])
    require(len(data["archive"])==N and totals["all"]["streams"]==N*11,"missing replay")
    for g in ("core","all"):
        require(totals[g]["added"]==report["totals"][g+"/active"]["recovered"],"tally")
        print(g,dict(totals[g]))
    for k,r in sorted(by_size.items()):
        print(k,dict(r))
    print("witnesses",len(gaps),gaps[:2])
    seal("witness49",dict(source=ref,results=tag,verification=pin(HERE/"witness49.py"),
             totals=totals,by_size={str(k):r for k,r in by_size.items()},gaps=gaps),mode)


if __name__=="__main__":
    audit(sys.argv[1])
