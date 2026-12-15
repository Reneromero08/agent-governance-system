"""Grade every case, both members and the loss caused by obsolete evidence.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
from collections import Counter,defaultdict
from source59 import require,WINDOW,HORIZON
from run59 import N,FIRST,NOVEL,FAR,PAIRS,TRI,FIVE,SEVEN,RESET,DOUBLE,THREE,CROSS,QUAD,LIFT,RELAY,SMALL,ORBITS,worlds,historical,LONG,pick
from meter59 import CAPS
from grade50 import mark
from grade48 import CORE,PRIMARY,paired
from random import Random
from blind50 import halves

SHIFTS = dict(near=PAIRS,third=TRI,fifth=FIVE,seventh=SEVEN,obsolete=RESET,double=DOUBLE,cascade=THREE,remote=CROSS,quartet=QUAD,aliasing=LIFT,relay_pair=RELAY,small_pair=SMALL)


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
        require(set(bag)==set(schedules) and len(bag)==44,"case loss")
        for name,sides in schedules.items():
            targets = sides[LONG:]
            jobs,book = pick(future,targets)
            item = bag[name]
            scopes = [name,"all"]
            if name not in (*SMALL,*RELAY):
                scopes.append("legacy")
            else:
                scopes.append("fresh")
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
            diagnostics["activated"] += int(bool(info["promoted"]))
            diagnostics["revisions"] += max(0,len(info["promoted"])-1)
            diagnostics["resets"] += int(info["cut"]>0)
            diagnostics["contradictions"] += sum(q[2] for q in info["tests"])
            log = info["contests"]
            diagnostics["offered"] += sum(group[2] for group in info["rounds"])
            diagnostics["engaged"] += int(bool(log))
            diagnostics["contest_dates"] += len({row[0] for row in log})
            diagnostics["weak_dates"] += len({row[0] for row in log if row[4]<13})
            diagnostics["switch"] += int(info["trace"]!=item["notes"]["one"]["trace"])
            diagnostics["zero_dates"] += len({row[0] for row in log if not row[4]})
            for d in range(1,4):
                diagnostics["kind"+str(d)] += sum(z[3]==d for z in log)
            diagnostics["overlaps"] += sum(q[3] for q in info["tests"])
        for scope,row in hits.items():
            groups[scope].append(dict(row))
        for scope in SHIFTS:
            for k in CAPS:
                twins[scope][k] += int(hits[scope][k]==2)
    intervals = {}
    for scope in ("fresh",*RELAY,*SMALL,"digits",*ORBITS,"ordinary","core","novel","far","traps","changed","unchanged","single","new","prior","hard",
                  *SHIFTS,*NOVEL,*FAR,PAIRS[1],TRI[1],FIVE[1],SEVEN[1],RESET[1],DOUBLE[1],THREE[1],CROSS[1],QUAD[1],LIFT[1]):
        require(len(groups[scope])==N,"incomplete")
        intervals[scope] = {k:paired(groups[scope],k) for k in CAPS if k!="active"}
    for scope in ("legacy","all"):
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
    require(row("all")["n"]==44*N and row("core")["n"]==6*N,"bank")
    def lead(scope,other):
        return intervals[scope][other]["lo"]>0 and row(scope)["wrong"]<=row(scope,other)["wrong"]
    def improves(scope):
        return (row(scope)["verified"]>=row(scope,"rollback")["verified"]
                and row(scope)["wrong"]<=row(scope,"rollback")["wrong"])
    def win(scope,alternatives):
        return all(lead(scope,k) for k in alternatives) and not row(scope)["wrong"]
    gates = dict(
        hard=all(lead("hard",k) for k in ("rollback","random","r57","unbound","guard"))
            and row("hard")["verified"]>=4*N and not row("hard")["wrong"],
        main=all(lead("legacy",k) for k in ("rollback","random","r57","guard")),
        challenge=win("fresh",("rollback","r57","random")) and row("fresh")["verified"]>=3*N,
        separation=all(lead("hard",k) for k in ("rollback","rotate","shuffled","frozen")),
        branching=lead("all","one"),
        breadth=all(lead("hard",k) for k in ("top","floor")),
        retry=lead("all","once"),
        short=row("hard","short")["verified"]>=row("hard")["verified"] and not row("hard","short")["wrong"],
        retention=improves("core") and not row("core")["wrong"] and row("core")["peak"]<=256,
        other=all(improves(s) for s in ("single","traps","digits","novel","far","seventh","obsolete")),
        safety=not any(row(s)["wrong"] for s in ("fair","late","interrupted",ORBITS[-1])) and not row("all")["bad"],
        economy=all(improves(s) and row(s)["bill"]<=row(s,"rollback")["bill"] and
                    row(s)["paid"]<=row(s,"rollback")["paid"] for s in ("all","legacy")))
    for scope in ("fresh","hard","legacy","all"):
        print(scope,"verified wrong paid bill peak",flush=True)
        for k in CAPS:
            print(k,*(row(scope,k)[f] for f in ("verified","wrong","paid","bill","peak")))
    print("pairs",dict(twins),"diagnostic",dict(diagnostics),"gates",gates,flush=True)
    return dict(totals=totals,bags=groups,gates=gates,intervals=intervals,
                diagnostics=diagnostics,pairs=twins,failures=failures)
