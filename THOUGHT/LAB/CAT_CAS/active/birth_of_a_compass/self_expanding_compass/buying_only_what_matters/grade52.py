"""Grade information, errors and entire prices. Keep short laws and near doubles paired.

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
from lesson52 import require,WINDOW,HORIZON
from run52 import N,FIRST,NOVEL,FAR,PAIRS,worlds,historical,LONG,pick
from meter52 import ARMS
from grade50 import mark
from grade48 import CORE,PRIMARY,paired
from blind50 import halves


def evaluate(archive):
    code,rule,*_ = historical()
    totals = defaultdict(Counter)
    groups = defaultdict(list)
    diagnostics = Counter()
    rates = defaultdict(Counter)
    paired_hits = Counter()
    failures = []
    for i,bag in enumerate(archive):
        seed = FIRST+10*i
        future = halves(seed+2,HORIZON,code,rule)
        hits = defaultdict(Counter)
        schedules = dict(worlds(seed))
        require(set(bag)==set(schedules) and len(bag)==18,"case loss")
        for name,sides in schedules.items():
            targets = sides[LONG:]
            jobs,book = pick(future,targets)
            item = bag[name]
            scopes = [name,"all"]
            for scope,keys in (("ordinary",PRIMARY),("core",CORE),("novel",NOVEL),
                               ("far",FAR),("near",PAIRS),("stable",(*NOVEL,*FAR,*PAIRS))):
                if name in keys:
                    scopes.append(scope)
            cache = {}
            require(set(item["rows"])==set(ARMS)==set(item["notes"]),"arm set")
            for k,(table,n,bill,released) in item["rows"].items():
                info = item["notes"][k]
                require(0<n<=ARMS[k][-1] and n==info["used"]+1 and
                        released==int(bool(table)),"bad billing")
                key = str(table)
                if key not in cache:
                    cache[key] = mark(table,targets,jobs,book,code,rule)
                grade = cache[key]
                def error(t,x):
                    return x!=2*sides[LONG-WINDOW+t]-1
                wrong = released-grade["exact"]
                bad = sum(error(t,x) for t,x,s,f in info["fired"])
                old = sum(error(t,x) for t,x in info["new"])
                w = info["work"]
                metrics = dict(n=1,verified=grade["verified"],wrong=wrong,
                    abstain=1-released,bad=bad,old_bad=old,paid=n,bill=bill+grade["cost"],
                    training=bill,followup=grade["cost"],work=sum(w.values()),
                    contrast=info["probes"],emitted=len(info["fired"]),
                    bypass=w.get("bypass",0),synthetic=w.get("synthetic",0),
                    partial=int(released and info["remaining"]>0),promotions=len(info["promoted"]))
                for scope in scopes:
                    acc = totals[scope+"/"+k]
                    acc.update(metrics)
                    acc["peak"] = max(acc["peak"],n)
                    hits[scope][k] += grade["verified"]
                if k=="active":
                    for t,x,s,f in info["fired"]:
                        rates[str((s,f))].update(n=1,bad=int(error(t,x)),inverted_bad=int(error(t,-x)))
                    if bad or old or wrong or (name in (*CORE,*FAR,*NOVEL,*PAIRS) and not grade["verified"]):
                        failures.append([i,name,wrong,bad,info["remaining"],info["promoted"]])
                    if released and name=="word":
                        evil = targets.copy()
                        evil[0] ^= 1
                        counter = mark(table,evil,*pick(future,evil),code,rule)
                        require(grade["exact"]+counter["exact"]<=1,"impossible")
                        diagnostics.update(terminal_controls=1,terminal_wrong=1-counter["exact"])
            if name in PAIRS:
                other = schedules[PAIRS[0]]
                witness = item["notes"]["active"]["witness"]
                if name==PAIRS[1]:
                    diffs = [t for t,a,*_ in witness if sides[LONG-WINDOW+t]!=other[LONG-WINDOW+t]]
                    changed = witness!=bag[PAIRS[0]]["notes"]["active"]["witness"]
                    require(diffs or not changed,"unpaid divergence")
                    diagnostics.update(sampled_exception=int(bool(diffs)),different_history=int(changed))
            if item["notes"]["price"]["trace"]!=item["notes"]["active"]["trace"]:
                diagnostics["price_trace_differences"] += 1
        for scope,row in hits.items():
            groups[scope].append(dict(row))
        for k in ARMS:
            paired_hits[k] += int(hits["near"][k]==2)
    intervals = {}
    for scope in ("ordinary","core","novel","far","near","outside",*NOVEL,*FAR):
        require(len(groups[scope])==N,"incomplete")
        intervals[scope] = {k:paired(groups[scope],k) for k in ARMS if k!="active"}
    for scope in ("ordinary","core","novel","far","near","fair","late","interrupted","all"):
        print(scope,"verified wrong paid bill peak bad fired skipped partial",flush=True)
        for k in ARMS:
            row = totals[scope+"/"+k]
            print(k,*(row[f] for f in ("verified","wrong","paid","bill","peak","bad","emitted",
                                      "bypass","partial")),flush=True)
    def row(s,k="active"):
        return totals[s+"/"+k]
    require(row("all")["n"]==18*N and row("core")["n"]==6*N,"missing bank")
    gates = dict(
        readings=row("all")["emitted"]>=1000 and not row("all")["bad"] and
            not row("all")["old_bad"] and all(r["inverted_bad"]==r["n"] for r in rates.values()),
        learning=intervals["novel"]["map_only"]["lo"]>0 and not row("novel")["wrong"],
        targeting=intervals["novel"]["sensor_only"]["lo"]>0 and
            row("novel")["paid"]<row("novel","sensor_only")["paid"] and not row("novel")["wrong"],
        expansion=intervals["novel"]["rollback"]["lo"]>0 and
            all(row(s)["verified"]*2>=N for s in NOVEL) and not row("novel")["wrong"],
        efficient=all(row("novel")["verified"]>=row("novel",k)["verified"] and
            row("novel")["bill"]<row("novel",k)["bill"] for k in ("broad","broad_sensor","cautious"))
            and not row("novel")["wrong"],
        reach=all(row(s)["verified"]*2>=N for s in FAR) and not row("far")["wrong"],
        twins=paired_hits["active"]*2>=N and not row("near")["wrong"],
        retention=row("core")["verified"]>=row("core","rollback")["verified"]
            and not row("core")["wrong"] and row("core")["peak"]<=256,
        safety=not any(row(s)["wrong"] for s in ("fair","late","interrupted")),
        simple=intervals["novel"]["price"]["lo"]>0 and not row("novel")["wrong"])
    print("novel",intervals["novel"],"pairs",dict(paired_hits),"rates",dict(rates),
          "diagnostic",dict(diagnostics),"gates",gates,flush=True)
    return dict(totals=totals,bags=groups,gates=gates,intervals=intervals,rates=rates,
                diagnostics=diagnostics,pairs=paired_hits,failures=failures)
