"""Open futures only after the sealed purchase and prediction record.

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
from bridge49 import require,checked,historical,halves,pick,PRIMARY,LONG
from meter49 import CAPS,WINDOW
from grade48 import paired,CORE,STRESS


def mark(entry,sides,future,code,rule):
    truth = sides[LONG:]
    jobs,book = pick(future,truth)
    cache,results = {},{}
    for k,(forecast,paid,fee,complete) in entry["rows"].items():
        require(1<=paid<=dict(CAPS,long44=LONG)[k] and complete==int(bool(forecast)),"cap")
        key = str(forecast)
        if key not in cache:
            cache[key] = checked(forecast,truth,jobs,book,code,rule)
        grade = cache[key]
        info = entry["notes"].get(k,{})
        additions = info.get("new",[])
        bad = sum(x!=2*sides[LONG-WINDOW+t]-1 for t,x in additions)
        results[k] = dict(**grade,paid=paid,bill=fee+grade["cost"],wrong=complete-grade["exact"],
                          recovered=len(additions),bad=bad,comparisons=2*info.get("probes",0),
                          work=sum(info.get("work",{}).values()))
        require(complete==grade["complete"] and 2*info.get("probes",0)==
                info.get("work",{}).get("equalities",0),"meter drift")
    return results


def evaluate(data,schedules,first,n,old):
    code,rule,*_ = historical()
    exposed = []
    for i,k,entry in data["old"]:
        seed = old+10*i
        outcome = mark(entry,dict(schedules(seed))[k],halves(seed+2,128,code,rule),code,rule)
        exposed.append([i,k,outcome])
    require(len(exposed)==51,"lost seen challenges")
    print("exposed repairs and wrong",[(who,sum(r[who]["verified"] for _,k,r in exposed if k in CORE),
            sum(r[who]["wrong"] for _,k,r in exposed)) for who in exposed[0][2]])
    totals = defaultdict(Counter)
    bags = defaultdict(list)
    misses = []
    unique = set()
    require(len(data["archive"])==n,"lost bags")
    for i,bag in enumerate(data["archive"]):
        seed = first+10*i
        future = halves(seed+2,128,code,rule)
        group = defaultdict(Counter)
        require(set(bag)==set(dict(schedules(seed))),"missing schedule")
        for name,sides in schedules(seed):
            entry = bag[name]
            scores = mark(entry,sides,future,code,rule)
            require(set(scores)==set(CAPS)|({"long44"} if name in PRIMARY else set()),"missing rival")
            for t,x in entry["notes"]["active"]["new"]:
                unique.add((i,t,x))
            for key,r in scores.items():
                scopes = [name,"all"] if key!="long44" else [name]
                if name in PRIMARY:
                    scopes.append("primary")
                if name in CORE and key!="long44":
                    scopes.append("core")
                if name in STRESS:
                    scopes.append("stress")
                for scope in scopes:
                    row = totals[scope+"/"+key]
                    row.update(r)
                    row["peak"] = max(row["peak"],r["paid"])
                    row["n"] += 1
                    group[scope][key] += r["verified"]
            if (name in CORE and not scores["active"]["verified"]) or any(
                    s["wrong"] or s["bad"] for s in scores.values()):
                misses.append([i,name,{k:[r["verified"],r["wrong"],r["bad"]] for k,r in scores.items()}])
        for s,r in group.items():
            bags[s].append(dict(r))
    comparisons = {s:{k:paired(bags[s],k) for k in bags[s][0] if k!="active"}
                   for s in ("primary","core","interrupted")}
    for s in ("primary","core","stress","interrupted","trap"):
        print(s,"verified wrong paid bill peak recovered bad")
        for k in (*CAPS,"long44"):
            if s+"/"+k in totals:
                r = totals[s+"/"+k]
                print(k,*[r[x] for x in ("verified","wrong","paid","bill","peak","recovered","bad")])
    long = totals["primary/long44"]
    require(long["n"]==3*n and totals["core/active"]["n"]==6*n,"coverage")
    targets = {}
    for name,scale in (("active",40),("longer",26),("small",64),("tiny",100)):
        r = totals["primary/"+name]
        targets[str(scale)] = (r["verified"]>=long["verified"] and not r["wrong"]
            and r["peak"]*scale<=LONG and r["bill"]<long["bill"]
            and all(totals[s+"/"+name]["complete"]*10<=n for s in STRESS))
    core = totals["core/active"]
    r47 = totals["core/r47"]
    allrows = totals["all/active"]
    checks = dict(sensor=allrows["recovered"]>0 and not allrows["bad"] and not core["wrong"]
                      and all(comparisons["core"][k]["lo"]>0 for k in ("parent","placebo","neon")),
                  retained=core["verified"]>=r47["verified"] and core["bill"]<r47["bill"]
                           and not core["wrong"],
                  learned_over_manual=comparisons["core"]["manual"]["lo"]>0,
                  interrupted=not totals["interrupted/active"]["wrong"])
    print("targets",targets,"checks",checks,"core",comparisons["core"],"unique",len(unique))
    return dict(exposed=exposed,totals=totals,by_bag=bags,paired=comparisons,targets=targets,
                checks=checks,misses=misses,unique=len(unique))
