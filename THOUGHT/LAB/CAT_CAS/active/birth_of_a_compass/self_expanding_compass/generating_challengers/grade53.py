"""Evaluate original cases, planted ambiguity, transfer and retention separately.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
from source53 import require,WINDOW,HORIZON
from run53 import N,FIRST,NOVEL,FAR,PAIRS,TRI,FIVE,worlds,historical,LONG,pick
from meter53 import CAPS
from grade50 import mark
from grade48 import CORE,PRIMARY,paired
from blind50 import halves

SHIFTS = dict(near=PAIRS,third=TRI,fifth=FIVE)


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
        require(set(bag)==set(schedules) and len(bag)==22,"case loss")
        for name,sides in schedules.items():
            targets = sides[LONG:]
            jobs,book = pick(future,targets)
            item = bag[name]
            scopes = [name,"all"]
            for scope,keys in (("ordinary",PRIMARY),("core",CORE),("novel",NOVEL),
                               ("far",FAR),*SHIFTS.items()):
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
                    nested=w.get("nested",0),promotions=len(info["promoted"]))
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
            diagnostics["hand_changed"] += int(item["notes"]["hand"]["trace"]!=item["notes"]["active"]["trace"])
        for scope,row in hits.items():
            groups[scope].append(dict(row))
        for scope in SHIFTS:
            for k in CAPS:
                twins[scope][k] += int(hits[scope][k]==2)
    intervals = {}
    for scope in ("ordinary","core","novel","far",*SHIFTS,*NOVEL,*FAR,PAIRS[1],TRI[1],FIVE[1]):
        require(len(groups[scope])==N,"incomplete")
        intervals[scope] = {k:paired(groups[scope],k) for k in CAPS if k!="active"}
    def row(s,k="active"):
        return totals[s+"/"+k]
    require(row("all")["n"]==22*N and row("core")["n"]==6*N,"bank")
    gates = dict(
        rescue=twins["near"]["active"]*2>=N and not row("near")["wrong"]
            and intervals["near"]["rollback"]["lo"]>0,
        asking=intervals["near"]["screen"]["lo"]>0 and not row("near")["wrong"],
        specificity=intervals["near"]["false_phase"]["lo"]>0 and not row("near")["wrong"],
        transfer=all(twins[s]["active"]*2>=N and not row(s)["wrong"]
                     and intervals[s]["rollback"]["lo"]>0 for s in ("third","fifth")),
        retention=row("core")["verified"]>=row("core","rollback")["verified"]
            and not row("core")["wrong"] and row("core")["peak"]<=256,
        coverage=all(row(s)["verified"]>=row(s,"rollback")["verified"]
                     and not row(s)["wrong"] for s in ("novel","far")),
        safety=not any(row(s)["wrong"] for s in ("fair","late","interrupted")) and not row("all")["bad"],
        simple=all(intervals["near"][k]["lo"]>0 for k in ("hand","double","broad"))
            and not row("near")["wrong"],
        economy=row("all")["bill"]<=row("all","rollback")["bill"]
            and row("all")["verified"]>=row("all","rollback")["verified"]
            and row("all")["wrong"]<=row("all","rollback")["wrong"])
    for scope in ("core","novel","far",*SHIFTS,"all"):
        print(scope,"verified wrong paid bill peak nested",flush=True)
        for k in CAPS:
            print(k,*(row(scope,k)[f] for f in ("verified","wrong","paid","bill","peak","nested")))
    print("pairs",dict(twins),"diagnostic",dict(diagnostics),"gates",gates,flush=True)
    return dict(totals=totals,bags=groups,gates=gates,intervals=intervals,
                diagnostics=diagnostics,pairs=twins,failures=failures)
