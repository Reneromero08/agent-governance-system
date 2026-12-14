"""Test the frozen controller on streams of previously unseen tasks.

FRAME: calibration
CONSTRUCTION INPUTS: recovered program, length of service, actual halt site
VERIFICATION INPUTS: fresh books, independent labels, counterfactual costs and bootstrap
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from random import Random
import sys
from operator39 import OLD, ACTIONS, require
from sessions39 import FAMILIES, session, measure
from feedback39 import encode, stream
from policy39 import play
from reader39 import seal, restore, ident, load, digest, sources

MODEL = "0687ec0576bda2bddec3489ac2a2d48a66e28e3badef82426b328933ba32c254"
FIT = "3354f270322d83fbba776a35f05afec3d0cd2e0209ad709963f3119c835a5ee7"
SETS = dict(primary=(3930000,16,32,7,11), wide=(3940000,8,16,12,16))


def cold():
    pair, instruction = restore(MODEL)
    receipt = load("fit39.holo",FIT)
    exp = receipt["experiment"]
    require(receipt["reader"]==MODEL and load("reader39.holo",MODEL)["trial"]==ident(exp),"fit")
    require(encode(*instruction)==exp["payload"] and sources(*exp["input"])==exp["input"],"code")
    require(all(digest((OLD/f).read_bytes())==v for f,v in exp["inherited"].items()),"parent source")
    return pair,instruction,exp


def alt(plan,sites):
    a,b = plan[:2]
    return (a,b)+tuple((b if v==a else a) if i in sites else v for v in (a,b) for i in range(5))


def move(plan,action,site):
    require(action in plan[:2] and 0<=site<5, "feedback")
    return plan[2+5*(action==plan[1])+site]


def score(book,plan,exp):
    learned = stream(book,plan,True)
    first = plan[0]
    fixed = list(map(sum,zip(*(r[2] for r in book),strict=True)))
    off = stream(book,(first,)*6)
    require(off["total"]==fixed[first], "disabled")
    repeat = play(book,exp["repeat"])
    probes = play(book,exp["paid"]["best"][1][-1])
    oracle = sum(min(r[2]) for r in book)
    gaps = [book[i+1][2][a]-book[i+1][2][b]-1 for i,_,a,b,_ in learned["events"]]
    return dict(fixed=fixed,learned=learned["total"],control=learned["control"],
        switches=len(gaps), beneficial=sum(x>0 for x in gaps), loss=sum(x<0 for x in gaps),
        disabled=off["total"],flip=stream(book,alt(plan,{1,2,3,4}))["total"],
        cross=stream(book,alt(plan,{3}))["total"],replay=repeat["total"],
        forced=probes["total"],reruns=probes["probes"],oracle=oracle)


def checkpoint(book,plan,calls):
    action = plan[0]
    midpoint = len(book)//2
    spend = used = 0
    for i,(_,answer,fees,sites) in enumerate(book):
        if i==midpoint:
            saved = dict(state=action,prefix=spend)
            suffix = []
        used += calls[i][action]
        nxt = move(plan,action,sites[action]) if i<len(book)-1 else action
        price = fees[action]+int(i<len(book)-1)+int(action!=nxt)
        if i>=midpoint:
            suffix.append([action,answer,price,sites[action],nxt])
        spend += price
        action = nxt
    require(spend==stream(book,plan)["total"],"halfway")
    return dict(**saved,trace=ident(suffix),end=action,total=spend,calls=used)


def total(rows):
    fixed = list(map(sum,zip(*(r["fixed"] for r in rows),strict=True)))
    best = min(range(len(fixed)),key=fixed.__getitem__)
    stats = {k:sum(r[k] for r in rows) for k in rows[0] if k!="fixed"}
    diffs = [r["fixed"][best]-r["learned"] for r in rows]
    return dict(fixed=fixed,best=best,baseline=fixed[best],**stats,
                wins=sum(v>0 for v in diffs),ties=diffs.count(0),losses=sum(v<0 for v in diffs),
                worst=min(diffs),gain_ppm=round(1e6*sum(diffs)/fixed[best]))


def interval(groups):
    rng = Random(3930999)
    values = []
    for _ in range(2000):
        draw = [rng.choice(g) for g in groups for _ in g]
        baseline = min(map(sum,zip(*(v["fixed"] for v in draw),strict=True)))
        values.append(round(1e6*(1-sum(v["learned"] for v in draw)/baseline)))
    values.sort()
    return [values[50],values[1949]]


def evaluate(key,code,rule,plan,exp):
    base,count,length,lo,hi = SETS[key]
    records,breakdown,groups = [],{},[]
    for j,name in enumerate(FAMILIES):
        group = []
        for i in range(count):
            seed = base+100*j+i
            rows,peak,calls = measure(session(name,seed,length,lo,hi),code,rule,range(len(ACTIONS)))
            forecasts = {str(n):score(rows[:n],plan,exp) for n in (2,4,8,16,32) if n<=length}
            cp = checkpoint(rows,plan,calls)
            group.append(forecasts[str(length)])
            records.append(dict(name=name,seed=seed,receipt=ident((rows,calls)),peak=peak,
                     checkpoint=cp,prefixes=forecasts,calls=list(map(sum,zip(*calls,strict=True)))))
        groups.append(group)
        t = breakdown[name] = total(group)
        print(key,name,t["best"],t["baseline"],t["learned"],t["gain_ppm"],flush=True)
    prefix = {n:total([r["prefixes"][n] for r in records]) for n in records[0]["prefixes"]}
    combined = prefix[str(length)]
    ci = interval(groups)
    passed = ci[0]>0 and 100*combined["learned"]<=97*combined["baseline"]
    print(key,combined,ci,passed,flush=True)
    return dict(records=records,prefix=prefix,by_family=breakdown,interval_ppm=ci,passed=passed)


def grade(mode):
    (_,code),(rule,_,plan),exp = cold()
    results = {k:evaluate(k,code,rule,plan,exp) for k in SETS}
    return seal("sessions39.holo",mode,dict(reader=MODEL,fit=FIT,results=results,
                                           inputs=sources("grade39.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    grade(sys.argv[1])
