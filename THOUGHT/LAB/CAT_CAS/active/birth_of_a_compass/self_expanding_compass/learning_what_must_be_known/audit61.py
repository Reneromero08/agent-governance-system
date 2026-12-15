"""Post-grade reconstruction from paid signs and absolute calendar classes.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B ledger61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from collections import Counter,defaultdict
import sys
from source61 import HERE,require,fetch,seal,pin,inspect
from writer61 import load
from run61 import restore,FIRST,worlds,WINDOW,HORIZON,LONG,SMALL,ECHO,SPLIT,BRAID,FIELD,READER
from scalar58 import oracle
from audit60 import table

END = WINDOW-33
TARGET = range(WINDOW,WINDOW+HORIZON)
EXTENDED = (*SMALL,*ECHO,*SPLIT,*BRAID,*FIELD)


def possible(times,dates,d,need):
    # Group absolute dates by congruence at each allowed physical period.
    # A class missing both sets contributes exactly the zero signature.
    index = defaultdict(set)
    index[0].add(0)
    for h in range(2*d,640,d):
        columns = defaultdict(lambda:[0,0])
        for k,group in enumerate((times,dates)):
            for t in group:
                columns[t%h][k] |= 1<<(t//d)
        for mask,output in columns.values():
            index[mask].add(output)
    full = {a^b for key,values in index.items() for a in values for b in index.get(key^need,())}
    return index.get(need) or full,full


def reconstruct(e,obs):
    d,p = e["base"]
    law = oracle([(t,x) for t,x in obs if t<e["start"]],d,p,range(WINDOW+HORIZON))
    require(law and all(law[1]),"base incomplete")
    base = law[1]
    flips = [t for t,x in obs if x!=base[t]]
    require(len(flips)==e["deviation"] and next(iter(flips),None)==e["surprise"],"onset")
    estimates = [list(base[WINDOW:]) for _ in range(3)]
    unique = [True]*3
    rivals = {}
    skipped = []
    for r in sorted({t%d for t in flips}):
        times = [t for t,x in obs if t%d==r]
        dates = [t for t in TARGET if t%d==r]
        need = sum(1<<(t//d) for t in flips if t%d==r)
        shortest,full = possible(times,dates,d,need)
        rivals[r] = (dates,shortest,full)
        # The frozen cache stores the shopping window and the target.
        # It has no bit for a guard date. A guard deviation rebuilds
        # from the whole prefix, but later matching guard signs never
        # filter the cache. The strict control always uses all signs.
        last = max(t for t in flips if t%d==r)
        used = [t for t in times if t<END or t<=last]
        cached = shortest
        if used!=times:
            cached,_ = possible(used,dates,d,need)
            skipped.extend(t for t in times if t not in used)
        for i,words in enumerate((cached,full,shortest)):
            unique[i] &= len(words)==1
            if len(words)==1:
                word = next(iter(words))
                for t in dates:
                    if word&(1<<(t//d)):
                        estimates[i][t-WINDOW] *= -1
    outputs = [x if ok else None for x,ok in zip(estimates,unique,strict=True)]
    return *outputs,base,rivals,sorted(skipped)


def diagnose(seq,base,d,rivals):
    actual = {t%d for t in TARGET if seq[t]!=base[t]}
    causes = []
    if actual-set(rivals):
        causes.append("quiet")
    for dates,shortest,full in rivals.values():
        truth = sum(1<<(t//d) for t in dates if seq[t]!=base[t])
        if truth not in full:
            causes.append("outside")
        elif truth not in shortest:
            causes.append("longer")
    return "+".join(sorted(set(causes)))


def audit(mode):
    *_,rules,level,feature,learner,params,key = load()
    bags,tags = restore()
    result,res = fetch("results61")
    require(result["sources"]==tags and key==READER,"lineage")
    total = Counter()
    groups = defaultdict(Counter)
    examples = {}
    for i,bag in enumerate(bags):
        sols = dict(worlds(FIRST+10*i))
        for name,entry in bag.items():
            seq = [2*x-1 for x in sols[name][LONG-WINDOW:]]
            obs = inspect(entry,feature,learner,rules,params)
            require(all(x==seq[t] for t,x in obs),"measurement")
            note = entry["notes"]["active"]
            pred,paid,bill,released = entry["rows"]["active"]
            forecast = table(pred)
            truth = seq[WINDOW:]
            good = int(forecast==truth)
            status = "correct" if good else "error" if released else "silent"
            total.update(n=1,signs=len(obs),paid=paid,training=bill,work=sum(note["work"].values()),
                         verified=good,wrong=released-good,abstain=1-released)
            e = note.get("experiment")
            if not e:
                groups["fallback"][status] += 1
                continue
            expected,strict,fresh,base,rivals,skipped = reconstruct(e,obs)
            require(expected==forecast and strict==table(entry["rows"]["strict"][0]),
                    f"reconstruction {i} {name}")
            adjusted = "correct" if fresh==truth else "error" if fresh else "silent"
            groups["all_signs"][adjusted] += 1
            if skipped:
                groups["cached"].update(episodes=1,signs=len(skipped))
            if fresh!=forecast:
                require(skipped,"missing cache witness")
                groups["changed"][status+" to "+adjusted] += 1
                examples[i,name,"cache"] = [i,name,"cache",status,adjusted,e["base"],e["surprise"],skipped,
                    [t for t in TARGET if fresh and fresh[t-WINDOW]!=base[t]]]
            onset = e["surprise"]
            when = "none" if onset is None else "guard" if onset>=END else "early"
            reason = ("cache" if fresh!=forecast else diagnose(seq,base,e["base"][0],rivals)) if status=="error" else ""
            require(bool(reason)==(status=="error"),"unexplained")
            for label in ("opening",name,"extended" if name in EXTENDED else "outside_extended"):
                for group in (label,label+"/"+when):
                    groups[group][status] += 1
                    if reason:
                        groups[group][reason] += 1
            if reason or when=="guard":
                examples.setdefault((name,when,status,reason),[i,name,when,status,reason,e["base"],onset,
                    [t for t in TARGET if seq[t]!=base[t]],
                    [t for t in TARGET if forecast and forecast[t-WINDOW]!=seq[t]]])
    active = result["totals"]["all/active"]
    require(all(total[k]==active[k] for k in ("n","paid","training","work","verified","wrong","abstain")),
            "charges or outcomes")
    print("replayed",dict(total))
    for label in ("fallback","opening","opening/guard","extended","extended/guard","late","late/guard",
                  "cached","changed","all_signs"):
        print(label,dict(groups.get(label,{})))
    seal("audit61",dict(results=res,code=[pin(HERE/"audit61.py"),
         pin(HERE.parent/"inventing_a_reference"/"audit60.py"),
         pin(HERE.parent/"learning_to_test_its_clock"/"scalar58.py")],
         totals=total,groups=groups,witnesses=list(examples.values())),mode)


if __name__=="__main__":
    audit(sys.argv[1])
