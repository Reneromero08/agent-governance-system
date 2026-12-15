"""Which of the buyer's claims survive every compatible expanded clock?

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
import sys
from lesson52 import HERE,WINDOW,HORIZON,fetch,seal,pin,require
from receipt52 import inspect,lift
from run52 import restore,worlds,NOVEL,FAR,PAIRS,FIRST,LONG,READER
from twelfth52 import load
from verify50 import scalar
from rivals52 import survivors,target_masks


def compare(events,d,p,forecast,work):
    twin = lift(events,d,p,forecast)
    pos = sum(1<<t for t,x in events if x>0)
    neg = sum(1<<t for t,x in events if x<0)
    work["setup"] += 65*len(events)
    expected = sum(1<<i for i,x in enumerate(forecast) if x==1)
    full = (1<<HORIZON)-1
    laws = survivors(events,work)
    require((d,p) in laws and (not twin or (2*d,1) in laws),"lost lift")
    first = None
    conflict = 0
    for width,phase in laws:
        high,low = target_masks(pos,neg,width,phase)
        work["blocks"] += ((WINDOW+HORIZON-1)//width)*(2*65+8)
        slots = scalar(events,width,phase)
        require(slots is not None,"incompatible survivor")
        raw = [slots.get(t%width,0)*phase**(t//width%2) for t in range(WINDOW,WINDOW+HORIZON)]
        require(raw==[((high>>i)&1)-((low>>i)&1) for i in range(HORIZON)],"wrong dependencies")
        if high==expected and low==full^expected:
            continue
        conflict += 1
        if first is None:
            j = next(i for i,x in enumerate(raw) if x!=forecast[i])
            t = WINDOW+j
            other = dict(slots)
            other[t%width] = -forecast[j]*phase**(t//width%2)
            require(all(other[u%width]*phase**(u//width%2)==x for u,x in events),"invalid rival")
            first = [width,phase,t,-forecast[j]]
    require(not twin or conflict,"missed one-cell witness")
    return dict(simple=twin,live=len(laws),conflict=conflict,first=first)


def audit(mode):
    archive,tags = restore()
    result,score = fetch("results52")
    rules,_,feature,learner,params,ref = load()
    require(tags==result["sources"] and ref==READER,"provenance")
    totals = defaultdict(Counter)
    examples = []
    work = Counter()
    for i,bag in enumerate(archive):
        sides = dict(worlds(FIRST+10*i))
        for name,entry in bag.items():
            observations = inspect(entry,feature,learner,rules,params)
            note = entry["notes"]["active"]
            table,n,bill,flag = entry["rows"]["active"]
            truth = sides[name]
            require(all(x==2*truth[LONG-WINDOW+t]-1 for t,x in observations),"bad observed sign")
            totals["all"].update(audited=1,signs=len(observations))
            if not note["promoted"] or not table:
                continue
            _,d,p,*_ = note["promoted"][-1]
            require(table[0]==1 and len(table[1])==HORIZON+1,"not a horizon record")
            forecast = table[1][1:]
            # No answer, schedule name or competing buyer enters this function.
            report = compare(observations,d,p,forecast,work)
            wrong = forecast!=[2*x-1 for x in truth[LONG:]]
            simple = bool(report["simple"])
            ambiguous = bool(report["conflict"])
            stats = Counter(releases=1,wrong=int(wrong),split=int(simple),
                            split_wrong=int(simple and wrong),ambiguous=int(ambiguous),
                            ambiguous_wrong=int(wrong and ambiguous),lone=int(report["live"]==1))
            if wrong and name==PAIRS[1]:
                parent = sides[PAIRS[0]]
                trail = note["witness"]
                hit = [t for t,*_ in trail if truth[LONG-WINDOW+t]!=parent[LONG-WINDOW+t]]
                visible = [t for t,x in observations if t in hit]
                stats.update(sampled=int(bool(hit)),visible=int(bool(visible)),
                             identical=int(trail==bag[PAIRS[0]]["notes"]["active"]["witness"]),
                             partial=int(note["remaining"]>0))
            for k in [name,"all"]+(["novel"] if name in NOVEL else [])+(
                       ["far"] if name in FAR else [])+(["near"] if name in PAIRS else []):
                totals[k].update(stats)
            examples.append([i,name,d,p,wrong,report])
    require(totals["all"]["wrong"]==result["totals"]["all/active"]["wrong"],"other errors")
    for key in ("all","novel","near","far","exception","outside"):
        print(key,dict(totals[key]),flush=True)
    seal("audit52",dict(sources=tags,grade=score,totals=totals,records=examples,work=work,
        inputs={f:pin(HERE/f) for f in ("diagnose52.py","receipt52.py","rivals52.py","verify52.py",
                    "Teacher.lean","oracle52.py")}),mode)


if __name__=="__main__":
    audit(sys.argv[1])
