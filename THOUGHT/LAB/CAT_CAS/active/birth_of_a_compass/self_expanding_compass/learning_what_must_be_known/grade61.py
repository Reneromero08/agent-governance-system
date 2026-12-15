"""Grade every case, both members and the loss caused by obsolete evidence.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from collections import Counter,defaultdict
from source60 import require,WINDOW,HORIZON
from run61 import BRAID,FIELD, N,FIRST,NOVEL,FAR,PAIRS,TRI,FIVE,SEVEN,RESET,DOUBLE,THREE,CROSS,QUAD,LIFT,RELAY,SMALL,ECHO,SPLIT,ORBITS,worlds,historical,LONG,pick
from meter61 import CAPS
from grade50 import mark
from grade48 import CORE,PRIMARY,paired
from random import Random
from blind50 import halves

SHIFTS = dict(near=PAIRS,third=TRI,fifth=FIVE,seventh=SEVEN,obsolete=RESET,double=DOUBLE,cascade=THREE,remote=CROSS,quartet=QUAD,aliasing=LIFT,relay_pair=RELAY,small_pair=SMALL,echo_pair=ECHO,split_pair=SPLIT)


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
        require(set(bag)==set(schedules) and len(bag)==52,"case loss")
        for name,sides in schedules.items():
            targets = sides[LONG:]
            jobs,book = pick(future,targets)
            item = bag[name]
            scopes = [name,"all"]
            if name not in (*BRAID,*FIELD):
                scopes.append("legacy")
            else:
                scopes.extend(["fresh","overlap" if name in BRAID else "field_pair"])
            if name in (*SMALL,*ECHO,*SPLIT,*BRAID,*FIELD):
                scopes.append("extended")
            if name in (*SMALL,*ECHO,*SPLIT):
                scopes.append("stress")
            for scope,keys in (("ordinary",PRIMARY),("core",CORE),("novel",NOVEL),
                               ("digits",ORBITS[:3]),("far",FAR),("traps",(*PAIRS,*TRI,*FIVE)),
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
            if "experiment" in info:
                e = info["experiment"]
                diagnostics.update(activated=1,awake=e["awake"],naive=e["naive"],blank=e["blank"],
                     surprised=int(bool(e["surprise"])),deviations=e["deviation"],lanes=len(e["lanes"]),
                     multi=int(len(e["lanes"])>1),double=sum(x[4]==2 for x in e["lanes"]),
                     consensus=sum(x[5]>1 and x[6]==1 for x in e["lanes"]))
                for other in ("stale","ask","split","quiet","single","flat","all"):
                    diagnostics["trace_"+other] += int(item["notes"][other]["trace"]!=info["trace"])
        for scope,row in hits.items():
            groups[scope].append(dict(row))
        for scope in SHIFTS:
            for k in CAPS:
                twins[scope][k] += int(hits[scope][k]==2)
    intervals = {}
    for scope in (*BRAID,*FIELD,*ECHO,*SPLIT,*RELAY,*SMALL,"digits",*ORBITS,"ordinary","core","novel","far","traps","changed","unchanged","single","new","prior","hard",
                  *SHIFTS,*NOVEL,*FAR,PAIRS[1],TRI[1],FIVE[1],SEVEN[1],RESET[1],DOUBLE[1],THREE[1],CROSS[1],QUAD[1],LIFT[1]):
        require(len(groups[scope])==N,"incomplete")
        intervals[scope] = {k:paired(groups[scope],k) for k in CAPS if k!="active"}
    for scope in ("stress","fresh","overlap","field_pair","extended","legacy","all"):
        # These deltas can exceed six per bag. Keep the old resampling law.
        intervals[scope] = {}
        for k in CAPS:
            if k=="active":
                continue
            delta = [r["active"]-r[k] for r in groups[scope]]
            rng = Random(480883)
            boots = sorted(sum(rng.choices(delta,k=N)) for _ in range(2000))
            intervals[scope][k] = dict(delta=sum(delta),lo=boots[49],hi=boots[1949],
                  win=sum(z>0 for z in delta),loss=sum(z<0 for z in delta))
    def row(s,k="active"):
        return totals[s+"/"+k]
    require(row("all")["n"]==52*N and row("core")["n"]==6*N,"bank")
    def lead(scope,other):
        return intervals[scope][other]["lo"]>0 and row(scope)["wrong"]<=row(scope,other)["wrong"]
    def improves(scope):
        return (row(scope)["verified"]>=row(scope,"rollback")["verified"]
                and row(scope)["wrong"]<=row(scope,"rollback")["wrong"])
    gates = dict(
        old=all(lead("stress",k) for k in ("rollback","anytime","reader59")),
        transfer=all(lead("fresh",k) for k in ("rollback","anytime","reader59")),
        depth=lead("overlap","single") and lead("extended","single"),
        interaction=all(lead("extended",k) for k in ("quiet","ask","split","all")),
        write=lead("extended","stale") and row("all")["verified"]==row("all","analytic")["verified"],
        timing=lead("extended","flat"),
        restraint=lead("extended","strict"),
        safety=not any(row(s)["wrong"] for s in ("late","interrupted","fair",ORBITS[-1],"field_pair"))
            and not row("all")["bad"] and not row("overlap")["wrong"],
        retention=all(improves(s) for s in ("legacy","hard","core","digits","traps","obsolete"))
            and not row("core")["wrong"] and row("core")["peak"]<=256,
        short=row("extended","short")["verified"]>row("extended","short_parent")["verified"]
            and row("extended","short")["verified"]>=row("extended")["verified"]
            and not row("extended","short")["wrong"],
        economy=all(improves(s) and row(s)["bill"]<=row(s,"rollback")["bill"] and
                    row(s)["paid"]<=row(s,"rollback")["paid"] for s in ("all","legacy")))
    for scope in ("stress","fresh","extended","all"):
        print(scope,"verified wrong paid bill peak",flush=True)
        for k in CAPS:
            print(k,*(row(scope,k)[f] for f in ("verified","wrong","paid","bill","peak")))
    print("pairs",dict(twins),"diagnostic",dict(diagnostics),"gates",gates,flush=True)
    return dict(totals=totals,bags=groups,gates=gates,intervals=intervals,
                diagnostics=diagnostics,pairs=twins,failures=failures)
