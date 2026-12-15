"""A separate decision process seals predictions before any future solver rows.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run46.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test forgetting using the worlds an incomplete rule can generate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter, defaultdict
from random import Random
import subprocess
import sys

from link46 import (ROOT, pin, lineage, ACTION, fetch, seal, historical, halves, pick,
                    paired, checked, PRIMARY, FUTURE, require, parent_files, old)
from pair45 import START as EXPOSED, orders, LONG
from buyer45 import verify as inherited
from trial45 import fixed
from peer45 import window
from measure46 import verify, WINDOW
from fit46 import sources

LESSON = "bd0b5a2e10893154f5fc9deaab0a6f2ead043296a3cc374e6794f9984801b3b5"
START = 4622000
COUNT = 48


def settings():
    obj,ref = fetch("lesson46")
    require(ref==LESSON and obj["files"]==sources() and obj["source"]==ACTION,"lesson drift")
    lesson = obj["lesson"]
    require(lesson["practice"]==["none",0],"wrong practice baseline")
    return {"practice":lesson["practice"],"learned":lesson["winner"],
            "hard":["hard",0],"simple":["retired",2]}


def files():
    return dict(ancestor=parent_files(),induction=sources(),
                buyer=pin(ROOT/"measure46.py"),protocol=pin(ROOT/"protocol.md"),
                run=pin(ROOT/"run46.py"))


def schedules(seed):
    yield from orders(seed)
    # Alternate signs and random rotations. The learner never receives
    # the order, switch point, length, population type, or simulated mask.
    rng = Random(10000000+seed)
    w = rng.randint(13,28)
    word = [rng.randrange(2) for _ in range(w)]
    phase = rng.randrange(2)
    long = word+[phase^x for x in word]
    long[rng.randrange(w,2*w)] ^= 1
    origin = rng.randrange(2*w)
    stable = [long[(t+origin)%(2*w)] for t in range(LONG+FUTURE)]
    yield "alias",stable
    first = [rng.randrange(2) for _ in range(rng.randint(25,53))]
    cut = LONG-WINDOW+rng.randint(48,160)
    yield "change",[first[t%len(first)] for t in range(cut)]+stable[cut:]


def run_buyers(book,params,plans):
    wide = book[-WINDOW:]
    base,memory,terms = params
    before,meta = inherited(wide,*params,416,"compiled")
    terms_ = dict(before=before)
    notes = dict(before=meta)
    for key,rule in plans.items():
        out,detail = verify(wide,*params,rule)
        terms_[key],notes[key] = out,detail
        if key=="practice":
            require(out[:2]==before[:2] and out[3]==before[3] and
                    detail["trace"]==meta["trace"],"practice-only replay")
    return dict(terms=terms_,notes=notes)


def predict(mode):
    plans = settings()
    params = lineage()
    code,rule,*_ = historical()
    source,hash_ = old("pair_predictions45")
    require(hash_=="fdc74fbb2cd1265de43cf520567a210ab1225abe758d6044f64e5fe1a968e557",
            "wrong diagnostic")
    seed = EXPOSED+190
    sides = dict(orders(seed))["word"]
    _,book = pick(window(seed,code,rule,WINDOW),sides[LONG-WINDOW:LONG])
    prior = run_buyers(book,params,plans)
    require(prior["terms"]["before"]==source["records"][19]["word"]["terms"]["wide_compiled"],
            "exposed case")
    archive = []
    for i in range(COUNT):
        seed = START+10*i
        material = halves(seed,LONG,code,rule)
        bag = {}
        for name,sides in schedules(seed):
            _,book = pick(material,sides[:LONG])
            item = run_buyers(book,params,plans)
            if name in (*PRIMARY,"fair","late"):
                long,_,_ = fixed(book,params[0],params[1],"long")
                item["terms"].update(long)
            bag[name] = item
        archive.append(bag)
        if (i+1)%8==0:
            print("ungraded",i+1,flush=True)
    seal("predictions46",dict(archive=archive,lesson=LESSON,inputs=files(),prior=prior),mode)


def mark(seed,sides,items,future,code,rule):
    truth = sides[LONG:]
    jobs,book = pick(future,truth)
    grades = {}
    cache = {}
    for key,(table,paid,bill,wrote) in items["terms"].items():
        require(paid<=(LONG if key.startswith("long") else 640),"purchase cap")
        label = str(table)
        if label not in cache:
            cache[label] = checked(table,truth,jobs,book,code,rule)
        r = cache[label]
        selection = items["notes"].get(key,{}).get("selection",{})
        grades[key] = dict(**r,wrong=r["complete"]-r["exact"],paid=paid,
                           bill=bill+r["cost"],writes=wrote,changed=selection.get("changed",0))
    return grades


def grade(mode):
    obj,ref = fetch("predictions46")
    require(obj["lesson"]==LESSON and obj["inputs"]==files() and len(obj["archive"])==COUNT,"drift")
    code,rule,*_ = historical()
    seed = EXPOSED+190
    diag = mark(seed,dict(orders(seed))["word"],obj["prior"],halves(seed+2,FUTURE,code,rule),code,rule)
    print("exposed",[(k,v["verified"],v["paid"]) for k,v in diag.items()])
    sums = defaultdict(Counter)
    groups = defaultdict(list)
    examples = []
    for i,bag in enumerate(obj["archive"]):
        seed = START+10*i
        future = halves(seed+2,FUTURE,code,rule)
        row = Counter()
        for name,sides in schedules(seed):
            grades = mark(seed,sides,bag[name],future,code,rule)
            for k,r in grades.items():
                for scope in ([name,"primary"] if name in PRIMARY else [name]):
                    c = sums[scope+"/"+k]
                    c.update(r)
                    c["peak"] = max(c["peak"],r["paid"])
                if name in PRIMARY:
                    row[k] += r["verified"]
            if name in ("alias","change"):
                groups[name].append({k:r["verified"] for k,r in grades.items()})
            if name in (*PRIMARY,"alias","change") and (
                    not grades["learned"]["verified"] or grades["learned"]["changed"]):
                examples.append([i,name,grades["before"],grades["learned"]])
        groups["primary"].append(dict(row))
    comparisons = {}
    for g,rows in groups.items():
        comparisons[g] = {}
        for k in rows[0]:
            c = sums[g+"/"+k]
            print(g,k,*[c[a] for a in ("verified","wrong","changed","peak","paid","bill")])
            if k!="learned":
                comparisons[g][k] = paired(rows,"learned",k)
    lead,long = sums["primary/learned"],sums["primary/long44"]
    hit = (lead["verified"]>=long["verified"] and not lead["wrong"] and lead["peak"]<=640
           and lead["bill"]<long["bill"] and sums["fair/learned"]["writes"]*10<=COUNT)
    print("target",hit,"noise",sums["fair/learned"]["writes"],"late",sums["late/learned"]["wrong"],
          "comparisons", {k:v["before"] for k,v in comparisons.items()})
    seal("scores46",dict(source=ref,target=hit,totals=sums,groups=groups,changes=examples,
         comparisons=comparisons,exposed=diag),mode)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        for args in (("fit46.py",),("run46.py","predict"),("run46.py","grade")):
            subprocess.run([sys.executable,"-B",str(ROOT/args[0]),*args[1:],"check"],check=True)
    elif len(sys.argv)==3 and sys.argv[2] in ("check","record"):
        {"predict":predict,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run46.py check, or predict|grade record|check")
