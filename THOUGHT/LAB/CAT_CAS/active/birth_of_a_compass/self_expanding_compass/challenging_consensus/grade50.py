"""Grade extended tables independently, including controls the old grammar cannot express.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
from blind50 import require,historical,halves,pick,checked,LONG,WINDOW,PRIMARY,LIMIT
from meter50 import CAPS
from books43 import b,join
from run50 import FIRST,N,worlds,NOVEL
from grade48 import CORE,paired


def mark(table,truth,jobs,book,code,rule):
    fallback = join(book)
    if not table:
        return dict(present=0,complete=0,exact=0,verified=0,cost=fallback)
    p,cycle = table
    d = len(cycle)
    require(p in (-1,1) and 1<=d<max(CAPS.values()) and all(x in (-1,1) for x in cycle),"clock")
    # Expand by concatenating whole blocks, then skip the terminal paid pose.
    series = list(cycle)
    while len(series)<129:
        series.extend(p*x for x in series[-d:])
    signs = series[1:129]
    arms = [16+int(x>0) for x in signs]
    expense = b.bill(book,arms)+1
    for a,job,row in zip(arms,jobs,book,strict=True):
        require(b.live(job,a,code,rule)==(row[2][a],row[3][a]),"cost")
    exact = all(2*bit-1==x for bit,x in zip(truth,signs,strict=True))
    grade = dict(present=1,complete=1,exact=int(exact),verified=int(exact and expense<fallback),
                 cost=expense)
    if d<=LIMIT:
        require(grade==checked(table,truth,jobs,book,code,rule),"inconsistent with original grader")
    return grade


def score(entry,sides,future,code,rule):
    truth = sides[LONG:]
    jobs,book = pick(future,truth)
    cache = {}
    results = {}
    require(set(entry["rows"])==set(CAPS),"missing buyer")
    for key,(table,n,fee,installed) in entry["rows"].items():
        info = entry["notes"][key]
        require(0<n<=CAPS[key] and n==info["used"]+1 and installed==int(bool(table)),"cap")
        label = str(table)
        if label not in cache:
            cache[label] = mark(table,truth,jobs,book,code,rule)
        grade = cache[label]
        bad = sum(x!=2*sides[LONG-WINDOW+t]-1 for t,x in info["new"])
        results[key] = dict(**grade,paid=n,bill=fee+grade["cost"],wrong=installed-grade["exact"],
            work=sum(info["work"].values()),bad=bad,expands=int(info.get("expanded",False)),
            born=len(info.get("promoted",[])),extended=int(bool(table) and len(table[1])>LIMIT),
            tests=info.get("challenges",0))
    return results


def evaluate(data):
    code,rule,*_ = historical()
    require(len(data["archive"])==N,"bag count")
    totals = defaultdict(Counter)
    bags = defaultdict(list)
    missed = []
    twins = Counter()
    for i,bag in enumerate(data["archive"]):
        seed = FIRST+10*i
        future = halves(seed+2,128,code,rule)
        grouped = defaultdict(Counter)
        require(set(bag)==set(dict(worlds(seed))),"case loss")
        for name,sides in worlds(seed):
            results = score(bag[name],sides,future,code,rule)
            scopes = [name,"all"]
            if name in NOVEL:
                scopes.append("novel")
            if name in PRIMARY:
                scopes.append("ordinary")
            if name in CORE:
                scopes.append("core")
            for k,row in results.items():
                for s in scopes:
                    r = totals[s+"/"+k]
                    r.update(row)
                    r.update(n=1)
                    r["peak"] = max(r["peak"],row["paid"])
                    grouped[s][k] += row["verified"]
            if name=="word":
                # Same paid record, first withheld sign inverted, all other signs equal.
                alternative = list(sides)
                alternative[LONG] ^= 1
                twin = score(bag[name],alternative,future,code,rule)
                for k,row in results.items():
                    require(row["exact"]+twin[k]["exact"]<=1,"impossible paired forecast")
                    twins[k] += twin[k]["wrong"]
            main = results["learned"]
            if main["wrong"] or main["bad"] or (name in (*CORE,*NOVEL,"outside") and not main["verified"]):
                missed.append([i,name,{k:[r["verified"],r["wrong"]] for k,r in results.items()}])
        for key,r in grouped.items():
            bags[key].append(dict(r))
    intervals = {}
    for scope in ("core","outside","novel",*NOVEL):
        values = [dict(r,active=r["learned"]) for r in bags[scope]]
        require(len(values)==N,"unpaired")
        intervals[scope] = {k:paired(values,k) for k in CAPS if k!="learned"}
    for s in ("core","outside",*NOVEL,"novel","fair","late","interrupted","all"):
        print(s,"verified wrong paid bill work peak expanded promoted")
        for k in CAPS:
            r = totals[s+"/"+k]
            print(k,*[r[f] for f in ("verified","wrong","paid","bill","work","peak","expands","born")])
    new,old = totals["novel/learned"],totals["core/learned"]
    require(new["n"]==3*N and old["n"]==6*N,"incomplete groups")
    outcome = dict(
        transfer=all(intervals["novel"][k]["lo"]>0 for k in ("memo","double","guard","testonly"))
            and all(totals[s+"/learned"]["verified"]*2>=N for s in NOVEL)
            and not new["wrong"] and not new["bad"],
        efficiency=new["verified"]>=totals["novel/broad"]["verified"]
            and new["bill"]<totals["novel/broad"]["bill"] and not new["wrong"],
        threshold=all(intervals["novel"][k]["lo"]>0 for k in ("eager","cautious")),
        retention=old["verified"]>=totals["core/guard"]["verified"] and not old["wrong"]
            and old["peak"]<=256,
        protection=all(not totals[s+"/learned"]["wrong"] for s in ("late","fair","interrupted")),
        exposed=totals["outside/learned"]["verified"]*10>=9*N and not totals["outside/learned"]["wrong"])
    print("checks",outcome,"novel",intervals["novel"],"twin errors",dict(twins))
    return dict(totals=totals,by_bag=bags,paired=intervals,checks=outcome,misses=missed,twins=twins)
