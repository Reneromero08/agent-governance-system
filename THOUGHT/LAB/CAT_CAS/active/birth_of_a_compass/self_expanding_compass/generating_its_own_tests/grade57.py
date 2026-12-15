"""Grade every case, both members and the loss caused by obsolete evidence.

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
from collections import Counter,defaultdict
from source57 import require,WINDOW,HORIZON
from run57 import N,FIRST,NOVEL,FAR,PAIRS,TRI,FIVE,SEVEN,RESET,DOUBLE,THREE,CROSS,QUAD,LIFT,worlds,historical,LONG,pick
from meter57 import CAPS
from grade50 import mark
from grade48 import CORE,PRIMARY,paired
from blind50 import halves

SHIFTS = dict(near=PAIRS,third=TRI,fifth=FIVE,seventh=SEVEN,obsolete=RESET,double=DOUBLE,cascade=THREE,remote=CROSS,quartet=QUAD,aliasing=LIFT)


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
        require(set(bag)==set(schedules) and len(bag)==36,"case loss")
        for name,sides in schedules.items():
            targets = sides[LONG:]
            jobs,book = pick(future,targets)
            item = bag[name]
            scopes = [name,"all"]
            if name not in (*QUAD,*LIFT):
                scopes.append("legacy")
            for scope,keys in (("ordinary",PRIMARY),("core",CORE),("novel",NOVEL),
                               ("far",FAR),("traps",(*PAIRS,*TRI,*FIVE)),
                               ("new",(QUAD[1],LIFT[1])),("prior",(DOUBLE[1],THREE[1],CROSS[1])),
                               ("hard",(DOUBLE[1],THREE[1],CROSS[1],QUAD[1],LIFT[1])),("single",(TRI[1],FIVE[1],THREE[0],CROSS[0])),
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
            info = item["notes"]["active"]
            diagnostics["changed_trace"] += int(item["notes"]["rollback"]["trace"]!=info["trace"])
            diagnostics["activated"] += int(bool(info["transitions"]))
            diagnostics["revisions"] += sum(start!=now[1:3] for start,now in
                zip(info["original"],info["promoted"],strict=True))
        for scope,row in hits.items():
            groups[scope].append(dict(row))
        for scope in SHIFTS:
            for k in CAPS:
                twins[scope][k] += int(hits[scope][k]==2)
    intervals = {}
    for scope in ("ordinary","core","novel","far","traps","changed","unchanged","single","new","prior","hard",
                  *SHIFTS,*NOVEL,*FAR,PAIRS[1],TRI[1],FIVE[1],SEVEN[1],RESET[1],DOUBLE[1],THREE[1],CROSS[1],QUAD[1],LIFT[1]):
        require(len(groups[scope])==N,"incomplete")
        intervals[scope] = {k:paired(groups[scope],k) for k in CAPS if k!="active"}
    def row(s,k="active"):
        return totals[s+"/"+k]
    require(row("all")["n"]==36*N and row("core")["n"]==6*N,"bank")
    def lead(scope,other):
        return intervals[scope][other]["lo"]>0 and row(scope)["wrong"]<=row(scope,other)["wrong"]
    def improves(scope):
        return (row(scope)["verified"]>=row(scope,"rollback")["verified"]
                and row(scope)["wrong"]<=row(scope,"rollback")["wrong"])
    def win(scope,alternatives):
        return all(lead(scope,k) for k in alternatives) and not row(scope)["wrong"]
    gates = dict(
        escape=win(THREE[1],("rollback","old")) and row(THREE[1])["verified"]*2>=N,
        extend=win(QUAD[1],("rollback","extra","old")) and row(QUAD[1])["verified"]*2>=N,
        lift=win(LIFT[1],("rollback","clean","round1")) and row(LIFT[1])["verified"]*2>=N,
        pooled=win("hard",("rollback","old","extra","unbound")),
        created=win("hard",("clean","round1","shortest","no_confirm")),
        simple=win("hard",("free","r52","broad","r54")),
        timing=win("hard",("early",)),
        single=10*row("single")["verified"]>=9*row("single","rollback")["verified"]
            and row("single")["wrong"]<=row("single","rollback")["wrong"],
        familiar=10*row("traps")["verified"]>=9*row("traps","rollback")["verified"]
            and row("traps")["wrong"]<=row("traps","rollback")["wrong"],
        retention=improves("core") and not row("core")["wrong"] and row("core")["peak"]<=256,
        reach=all(improves(s) and not row(s)["wrong"] for s in ("novel","far","seventh","obsolete")),
        safety=not any(row(s)["wrong"] for s in ("fair","late","interrupted")) and not row("all")["bad"],
        short=row("hard","short")["verified"]>=row("hard")["verified"] and not row("hard","short")["wrong"],
        economy=all(improves(s) and row(s)["bill"]<=row(s,"rollback")["bill"] for s in ("all","legacy")))
    for scope in ("core","novel","far","traps","changed","new","hard","single",*SHIFTS,"legacy","all"):
        print(scope,"verified wrong paid bill peak",flush=True)
        for k in CAPS:
            print(k,*(row(scope,k)[f] for f in ("verified","wrong","paid","bill","peak")))
    print("pairs",dict(twins),"diagnostic",dict(diagnostics),"gates",gates,flush=True)
    return dict(totals=totals,bags=groups,gates=gates,intervals=intervals,
                diagnostics=diagnostics,pairs=twins,failures=failures)
