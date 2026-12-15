"""Grade every case, both members and the loss caused by obsolete evidence.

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
from collections import Counter,defaultdict
from source54 import require,WINDOW,HORIZON
from run54 import N,FIRST,NOVEL,FAR,PAIRS,TRI,FIVE,SEVEN,RESET,worlds,historical,LONG,pick
from meter54 import CAPS
from grade50 import mark
from grade48 import CORE,PRIMARY,paired
from blind50 import halves

SHIFTS = dict(near=PAIRS,third=TRI,fifth=FIVE,seventh=SEVEN,obsolete=RESET)


def evaluate(archive):
    code,rule,*_ = historical()
    totals = defaultdict(Counter)
    groups = defaultdict(list)
    diagnostics = Counter()
    twins = defaultdict(Counter)
    failures = []
    for i,bag in enumerate(archive):
        seed = FIRST+10*i
        future = halves(seed+2,HORIZON,code,rule)
        hits = defaultdict(Counter)
        schedules = dict(worlds(seed))
        require(set(bag)==set(schedules) and len(bag)==26,"case loss")
        for name,sides in schedules.items():
            targets = sides[LONG:]
            jobs,book = pick(future,targets)
            item = bag[name]
            scopes = [name,"all"]
            for scope,keys in (("ordinary",PRIMARY),("core",CORE),("novel",NOVEL),
                               ("far",FAR),("traps",(*PAIRS,*TRI,*FIVE)),
                               ("changed",(PAIRS[1],TRI[1],FIVE[1])),("unchanged",(PAIRS[0],TRI[0],FIVE[0])),
                               *SHIFTS.items()):
                if name in keys:
                    scopes.append(scope)
            cache = {}
            require(set(item["rows"])==set(CAPS)==set(item["notes"]),"arm set")
            for k,(table,n,bill,released) in item["rows"].items():
                info = item["notes"][k]
                require(0<n<=CAPS[k] and n==info["used"]+1 and
                        released==int(bool(table)),"bad billing")
                key = str(table)
                if key not in cache:
                    cache[key] = mark(table,targets,jobs,book,code,rule)
                grade = cache[key]
                def error(t,x):
                    return x!=2*sides[LONG-WINDOW+t]-1
                wrong = released-grade["exact"]
                bad = sum(error(t,x) for t,x,s,f in info["fired"])+sum(error(t,x) for t,x in info["new"])
                w = info["work"]
                metrics = dict(n=1,verified=grade["verified"],exact=grade["exact"],wrong=wrong,
                    abstain=1-released,bad=bad,paid=n,bill=bill+grade["cost"],training=bill,
                    followup=grade["cost"],work=sum(w.values()),contrast=info["probes"],
                    emitted=len(info["fired"]),synthetic=w.get("synthetic",0),
                    survivors=info["live"],promotions=len(info["promoted"]))
                for scope in scopes:
                    acc = totals[scope+"/"+k]
                    acc.update(metrics)
                    acc["peak"] = max(acc["peak"],n)
                    hits[scope][k] += grade["verified"]
                if k=="active":
                    if bad or wrong or (name not in ("fair","late","interrupted") and not grade["verified"]):
                        failures.append([i,name,wrong,bad,info["remaining"],info["promoted"]])
                    if name=="word" and released:
                        evil = targets.copy()
                        evil[0] ^= 1
                        counter = mark(table,evil,*pick(future,evil),code,rule)
                        require(grade["exact"]+counter["exact"]<=1,"future leaked")
                        diagnostics.update(terminal=1,terminal_wrong=1-counter["exact"])
            for scope,(twin,perturbed) in SHIFTS.items():
                if name==perturbed:
                    other = schedules[twin]
                    obs = item["notes"]["active"]["witness"]
                    sampled = any(sides[LONG-WINDOW+t]!=other[LONG-WINDOW+t] for t,*_ in obs)
                    different = obs!=bag[twin]["notes"]["active"]["witness"]
                    require((sampled or not different) and other[LONG:]!=targets and
                            other[LONG-33:LONG-1]==sides[LONG-33:LONG-1],"invalid pair")
                    diagnostics[scope+"_exposed"] += int(sampled)
                    diagnostics[scope+"_changed"] += int(different)
            diagnostics["late_changed"] += int(item["notes"]["late_start"]["trace"]!=item["notes"]["active"]["trace"])
        for scope,row in hits.items():
            groups[scope].append(dict(row))
        for scope in SHIFTS:
            for k in CAPS:
                twins[scope][k] += int(hits[scope][k]==2)
    intervals = {}
    for scope in ("ordinary","core","novel","far","traps","changed","unchanged",
                  *SHIFTS,*NOVEL,*FAR,PAIRS[1],TRI[1],FIVE[1],SEVEN[1],RESET[1]):
        require(len(groups[scope])==N,"incomplete")
        intervals[scope] = {k:paired(groups[scope],k) for k in CAPS if k!="active"}
    def row(s,k="active"):
        return totals[s+"/"+k]
    require(row("all")["n"]==26*N and row("core")["n"]==6*N,"bank")
    gates = dict(
        acquisition=intervals["changed"]["rollback"]["lo"]>0 and not row("changed")["wrong"],
        coverage=intervals["traps"]["rollback"]["lo"]>0 and not row("traps")["wrong"],
        mechanism=all(intervals["traps"][k]["lo"]>0 for k in ("prior_only","exact","shift_only"))
            and not row("traps")["wrong"],
        timing=intervals["traps"]["late_start"]["lo"]>0
            and row("traps")["wrong"]<=row("traps","late_start")["wrong"],
        sparse=all(twins[s]["active"]*2>=N and not row(s)["wrong"] for s in ("near","third","fifth")),
        generalize=twins["seventh"]["active"]*2>=N and not row("seventh")["wrong"],
        forget=twins["obsolete"]["active"]*2>=N and not row("obsolete")["wrong"],
        retention=row("core")["verified"]>=row("core","rollback")["verified"]
            and not row("core")["wrong"] and row("core")["peak"]<=256,
        reach=all(row(s)["verified"]>=row(s,"r52")["verified"]
                  and not row(s)["wrong"] for s in ("novel","far")),
        safety=not any(row(s)["wrong"] for s in ("fair","late","interrupted")) and not row("all")["bad"],
        simple=all(intervals["traps"][k]["lo"]>0 for k in ("r52","broad","zero_start"))
            and not row("traps")["wrong"],
        economy=row("all")["bill"]<=row("all","rollback")["bill"]
            and row("all")["verified"]>=row("all","rollback")["verified"]
            and row("all")["wrong"]<=row("all","rollback")["wrong"])
    for scope in ("core","novel","far","traps","changed",*SHIFTS,"all"):
        print(scope,"verified wrong paid bill peak",flush=True)
        for k in CAPS:
            print(k,*(row(scope,k)[f] for f in ("verified","wrong","paid","bill","peak")))
    print("pairs",dict(twins),"diagnostic",dict(diagnostics),"gates",gates,flush=True)
    return dict(totals=totals,bags=groups,gates=gates,intervals=intervals,
                diagnostics=diagnostics,pairs=twins,failures=failures)
