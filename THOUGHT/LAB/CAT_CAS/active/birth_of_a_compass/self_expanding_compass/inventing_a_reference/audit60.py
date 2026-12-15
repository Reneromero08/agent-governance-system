"""Reconstruct active questions from receipts and count physical blind spots.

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
from collections import Counter,defaultdict
import sys
import numpy as np
from source60 import HERE,require,fetch,seal,pin,inspect
from writer60 import load,digits
from run60 import restore,FIRST,worlds,WINDOW,HORIZON,LONG,SMALL,ECHO,SPLIT,READER
from scalar58 import oracle

TARGET = range(WINDOW,WINDOW+HORIZON)
END = WINDOW-33
STRESS = (*SMALL,*ECHO,*SPLIT)


def replay(policy,note,observed):
    spec = note["reference"]
    start = spec["from_tick"]
    d,p = spec["base"]
    times = [row[0] for row in note["witness"]]
    arms = {r[0]:r[1] for r in note["witness"]}
    index = spec["opening_count"]
    before = [(t,x) for t,x in observed if t<start]
    law = oracle(before,d,p,range(WINDOW+HORIZON))
    require(law and all(law[1]) and times[index-1]==start-1,"provisional")
    signs = dict(observed)
    base = law[1]
    factors = list(range(2,640//d+1)) if 640%d else list(range(2,640//d))
    periods = [m*d for m in factors]
    # Generate the maximal elements by direct divisibility.
    largest = [h for h in periods if all(k==h or k%h for k in periods)]
    known = {h:{t%h for t,x in before} for h in largest}
    live = sum(len({t%h for t in TARGET}-known[h]) for h in largest)
    covered = 0
    surprise = None
    for t in range(start,END):
        if index==607:
            break
        gains = [h for h in largest if t%h not in known[h] and (t-WINDOW)%h<HORIZON]
        cost = policy[8*(t-start)//(END-start)]
        if not gains or 16*len(gains)<len(largest)*cost:
            continue
        require(t==times[index] and arms[t]==16+int(base[t]>0),"question")
        index += 1
        if t in signs:
            if signs[t]!=base[t]:
                surprise = t
                break
            covered += len(gains)
            for h in gains:
                known[h].add(t%h)
    require(spec["asked"]==index-spec["opening_count"] and
            spec["live"]==live and covered==spec["covered"],"coverage")
    require(times[-32:]==list(range(END,WINDOW-1)) and
            all(arms[t]==16+int(base[t]<0) for t in times[-32:]),"audit")
    require(index+spec["follow"]==len(times)-32 and
            spec["surprise"]==next((t for t,x in observed if base[t]!=x),None),"surprise")
    if not spec["surprise"]:
        return base[WINDOW:],base
    if surprise is None:
        return None,base
    # Independent predictions from each signed absolute period,
    # comparing to its first measurement. No residual table is reused.
    hosts = {}
    for h in periods:
        candidate = oracle(observed,h,p**(h//d%2),TARGET)
        if candidate:
            hosts[h] = tuple(x or base[t] for x,t in zip(candidate[1],TARGET,strict=True))
    require(sorted(hosts)==spec["survivors"],"survivors")
    distinct = set(hosts.values())
    return list(distinct.pop()) if len(distinct)==1 else None,base


def table(pred):
    if pred:
        p,tape = pred
        return [tape[j%len(tape)]*p**(j//len(tape)%2) for j in range(1,HORIZON+1)]


def audit(mode):
    code,*_,rules,level,feature,learner,params,reader = load()
    bags,shards = restore()
    result,sha = fetch("results60")
    require(reader==READER and result["sources"]==shards,"lineage")
    counts = Counter()
    groups = defaultdict(Counter)
    witnesses = []
    for i,bag in enumerate(bags):
        sols = dict(worlds(FIRST+10*i))
        for name,entry in bag.items():
            seq = [2*x-1 for x in sols[name][LONG-WINDOW:]]
            seen = inspect(entry,feature,learner,rules,params)
            require(all(x==seq[t] for t,x in seen),"measurement")
            note = entry["notes"]["active"]
            pred,paid,bill,accepted = entry["rows"]["active"]
            forecast = table(pred)
            truth = seq[WINDOW:]
            good = int(forecast==truth)
            status = "correct" if good else "error" if accepted else "silent"
            counts.update(n=1,signs=len(seen),paid=paid,training=bill,work=sum(note["work"].values()),
                          verified=good,wrong=accepted-good,abstain=1-accepted)
            if name in STRESS:
                groups["stress/"+status].update(total=1,unreached=int("reference" not in note))
            if "reference" not in note:
                require(entry["rows"]["rollback"][:2]==[pred,paid],"unmodified")
                continue
            counts["reference"] += 1
            estimate,base = replay(digits(code),note,seen)
            require(estimate==forecast,"prediction")
            d,p = note["reference"]["base"]
            direct = table(entry["rows"]["rollback"][0])
            oldgood = int(direct==truth)
            possible = []
            misses = []
            if name in STRESS:
                signal = np.array(seq,dtype=np.int8)
                for w in range(2*d,640,d):
                    if np.array_equal(signal[w:],signal[:-w]*p**(w//d%2)):
                        possible.append(w)
            if possible:
                w = possible[0]
                bought = {t%w for t,*_ in note["witness"]}
                filled = {t%w for t,x in seen}
                for t in TARGET:
                    if base[t]!=seq[t]:
                        misses.append("seen" if t%w in filled else "blank" if t%w in bought else "missed")
            surprise = note["reference"]["surprise"]
            count = dict(examined=1,corrected=good*(1-oldgood),lost=oldgood*(1-good),
                         alert=int(surprise is not None),late=int(bool(surprise and surprise>=END)),
                         recoverable=int(bool(possible)),seen=misses.count("seen"),
                         blank=misses.count("blank"),missed=misses.count("missed"),
                         complete=int(bool(misses and set(misses)=={"seen"})),
                         unwitnessed=int(bool(misses and "seen" not in misses)),cap=int(paid==640))
            for scope in {name,"reference","stress" if name in STRESS else "other"}:
                groups[scope+"/"+status].update(count)
            if name in STRESS and not good:
                witnesses.append([i,name,status,note["reference"],possible,misses])
    active = result["totals"]["all/active"]
    require(all(counts[k]==active[k] for k in ("n","paid","training","work","verified","wrong","abstain")),
            "charges or outcomes")
    print("replayed",dict(counts),flush=True)
    for status in ("correct","silent","error"):
        print(status,dict(groups["stress/"+status]),flush=True)
    seal("audit60",dict(results=sha,code=[pin(HERE/"audit60.py"),
          pin(HERE.parent/"learning_to_test_its_clock"/"scalar58.py")],
          totals=counts,groups=groups,witnesses=witnesses),mode)


if __name__=="__main__":
    audit(sys.argv[1])
