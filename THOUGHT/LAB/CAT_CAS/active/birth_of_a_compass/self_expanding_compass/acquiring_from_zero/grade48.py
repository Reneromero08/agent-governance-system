"""Score every prediction including failures, unrepresented clocks and erased trials.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
from random import Random
from transfer48 import historical,halves,pick,checked,require,PRIMARY,LONG
from buyer48 import WINDOW

LIMITS = dict(active=256,r47=640,long44=LONG,longer=384,small=160,tiny=102,
              bare=256,first=256,random=256,immediate=256,rollback=256)
CORE = (*PRIMARY,"alias","triple","change")
STRESS = ("late","outside","fair")


def mark(entry,sides,future,code,rule):
    truth = sides[LONG:]
    jobs,book = pick(future,truth)
    cache = {}
    grades = {}
    for key,(table,n,bill,installed) in entry["rows"].items():
        require(1<=n<=LIMITS[key] and installed==int(bool(table)),"budget")
        ident = str(table)
        if ident not in cache:
            cache[ident] = checked(table,truth,jobs,book,code,rule)
        grade = cache[ident]
        info = entry["notes"].get(key,{})
        learned = info.get("new",[])
        bad = sum(x!=2*sides[LONG-WINDOW+t]-1 for t,x in learned)
        grades[key] = dict(**grade,paid=n,bill=bill+grade["cost"],
                           wrong=grade["complete"]-grade["exact"],work=sum(info.get("work",{}).values()),
                           skips=1-grade["complete"],recovered=info.get("recovered",len(learned)),
                           early=info.get("early",0),bad_sensor=bad)
    return grades


def paired(rows,other):
    rng = Random(480883)
    delta = [r["active"]-r[other] for r in rows]
    require(all(-6<=v<=6 for v in delta),"bad bag counts")
    boot = sorted(sum(rng.choices(delta,k=len(delta))) for i in range(2000))
    return dict(delta=sum(delta),lo=boot[49],hi=boot[1949],
                win=sum(v>0 for v in delta),loss=sum(v<0 for v in delta))


def evaluate(data,schedules,first,n,old):
    code,rule,*_ = historical()
    exposed = []
    for i,entry in data["old"]:
        seed = old+10*i
        rows = mark(entry,dict(schedules(seed))["change"],
                    halves(seed+2,128,code,rule),code,rule)
        exposed.append([i,rows])
        print("previous refusal",i,{k:(v["verified"],v["paid"]) for k,v in rows.items()})
    bank = data["archive"]
    require(len(bank)==n,"lost bag")
    counts = defaultdict(Counter)
    cells = defaultdict(list)
    misses = []
    for i,bag in enumerate(bank):
        seed = first+10*i
        material = halves(seed+2,128,code,rule)
        grouped = defaultdict(Counter)
        for kind,sides in schedules(seed):
            names = set(LIMITS)
            if kind not in PRIMARY:
                names.remove("long44")
            require(set(bag[kind]["rows"])==names,"buyer loss")
            results = mark(bag[kind],sides,material,code,rule)
            for k,v in results.items():
                scopes = [kind]
                if kind in PRIMARY:
                    scopes.append("primary")
                if kind in CORE and k!="long44":
                    scopes.append("core")
                if kind in STRESS:
                    scopes.append("stress")
                for s in scopes:
                    r = counts[s+"/"+k]
                    r.update(v)
                    r["peak"] = max(r["peak"],v["paid"])
                    r["n"] += 1
                    grouped[s][k] += v["verified"]
            act = results["active"]
            if act["bad_sensor"] or act["wrong"] or (kind in CORE and not act["verified"]):
                misses.append([i,kind,{k:[v["verified"],v["wrong"]] for k,v in results.items()}])
        for scope,values in grouped.items():
            cells[scope].append(dict(values))
    comparisons = {}
    for scope,bags in cells.items():
        require(len(bags)==n,"missing grade")
        comparisons[scope] = {k:paired(bags,k) for k in bags[0] if k!="active"}
    for scope in ("primary","alias","triple","change","core","late","outside","fair","trap","interrupted"):
        print(scope,"verified wrong paid bill peak recovered bad")
        for k in LIMITS:
            label = scope+"/"+k
            if label in counts:
                row = counts[label]
                print(k,*[row[x] for x in ("verified","wrong","paid","bill","peak","recovered","bad_sensor")])
    long = counts["primary/long44"]
    require(counts["core/active"]["n"]==6*n and long["n"]==3*n,"incomplete")
    targets = {}
    for key,scale in (("longer",26),("active",40),("small",64),("tiny",100)):
        r = counts["primary/"+key]
        targets[scale] = (r["verified"]>=long["verified"] and r["wrong"]==0 and
                          scale*r["peak"]<=LONG and r["bill"]<long["bill"] and
                          all(counts[g+"/"+key]["complete"]*10<=n for g in STRESS))
    a,b = counts["core/active"],counts["core/r47"]
    checks = dict(retention=a["verified"]>=b["verified"] and a["bill"]<b["bill"] and a["wrong"]==0,
                  sensor=all(counts[g+"/active"]["bad_sensor"]==0 for g in (*CORE,*STRESS,"trap","interrupted"))
                         and a["recovered"]>0 and comparisons["core"]["bare"]["lo"]>0,
                  strategy=all(comparisons["core"][k]["lo"]>0 for k in ("random","first")),
                  blindspot=counts["trap/active"]["verified"]>counts["trap/first"]["verified"],
                  stress=all(counts[g+"/active"]["complete"]*10<=n for g in STRESS))
    print("targets",targets,"checks",checks,"core",comparisons["core"])
    return dict(totals=counts,by_bag=cells,paired=comparisons,targets={str(k):v for k,v in targets.items()},
                checks=checks,misses=misses,exposed=exposed)
