"""Clean per-start query replays followed by independent checks and grading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gap242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 bound the scalar cost of recovering all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter
from itertools import chain
from statistics import median

from bound235 import load,pins
from check_gap242 import check_lower,check_upper,exact,read_rows
from compass_lazy import Local,borrow
from compass_priority import Priority
from compass_window import COST,from_rows,scan
from hop242 import grade_gas
from lazy242 import tags
from partial242 import Archive,FIRST,Meter,WIDTH
from peel227 import digest,encoded,mode,need,save
from replay_window import blocks,rank
from stream242 import Online

SRC = ("gap242.py","compass_priority.py","check_gap242.py","make_gap242.py",
       "partial242.py","compass_lazy.py","stream242.py","lazy242.py","hop242.py",
       "sample242.json","offset242.json","mera242.json","mera242.py",
       "forecast240.py","forecast241.py","bound235.json","bound236.json",
       "compass_window.py","replay_window.py","lazy242.json","stream242.json",
       "window242.json","screen242.json","low_wave239.json","high_wave239.json",
       "extend240.json","gas240.json","first241.json","gas242.json")
POLICIES = ("original","widest","frequent","closest","balanced")


def walk(archive,policy,seed):
    meter = Meter(archive.read)
    with borrow(tags(archive.n)) as column:
        need(policy in POLICIES,"Policy")
        cls = Local if policy=="original" else Priority
        w = cls(column,WIDTH,meter.probe)
        w.policy = policy
        steps = []
        for members in w.hop(seed):
            depths = bytes(w.depth.get(i,0) for i in w.ids)
            need(sum(depths)==len(meter.calls),"Price drift")
            steps.append((depths,tuple(sorted(members))))
    need(len(meter.calls)==len(set(meter.calls)), "Repeated scalar")
    return steps,meter.calls


def online(archive):
    """Reproduce the previous streaming schedule, including its arrival order."""
    live = set()
    def sensor(i,k):
        need(i in live,"Future level")
        return archive.read(i,k)
    meter = Meter(sensor)
    log,last = [],{}
    with borrow(tags(archive.n)) as column:
        w = Online(column,WIDTH,meter.probe)
        for i in range(archive.n):
            live.add(i)
            start = len(meter.calls)
            w.add(i)
            for j,k in meter.calls[start:]:
                last[j] = i+1
            depths = bytes(w.reader.depth[j] for j in range(i+1))
            need(sum(depths)==len(meter.calls),"Streaming charge")
            log.append((depths,[w.parts[j] for j in range(i+1)]))
    return log,last,meter.calls


def forecast(a):
    reports,arms = {},{}
    for policy in POLICIES:
        routes,prices,first,full,traces = [],[],[],[],[]
        for seed in range(a.n):
            steps,calls = walk(a,policy,seed)
            routes.append(steps)
            prices.append(len(calls))
            first.append(sum(steps[0][0]))
            full.append(steps[-1][0].count(4))
            traces.append(digest(encoded(calls)))
        arms[policy] = routes
        reports[policy] = dict(histogram=dict(Counter(prices)),samples=prices,
                               median=median(prices),first=first,full=dict(Counter(full)),
                               trace_sha256=digest(encoded(traces)))
        print(policy,reports[policy]["histogram"],"full",reports[policy]["full"],flush=True)
    log,last,calls = online(a)
    routes = arms["balanced"]
    schedule = dict(policies=reports,online=calls,
                    balanced=[list(route[-1][0]) for route in routes],
                    groups_sha256=digest(encoded([[s for _,s in r] for r in routes])))
    return schedule,arms,log,last


def grade_routes(arms,log,rows):
    """Every tour is compared by membership, including the first answer."""
    truth = exact([r.x for r in rows])
    source = load("mera242.json")
    need([r.seed for r in rows]==source["seeds"] and
         [r.x for r in rows]==source["x_ticks"],"Different frozen coordinates")
    # Independently close the archived signed triples after the scalar replay.
    ref = [{i} for i in range(len(rows))]
    for t in source["guard"]:
        u = set().union(*(ref[i//2] for i in t))
        for j in u:
            ref[j] = u
    need(truth==ref,"Different reference partition")
    for walks in arms.values():
        for seed,path in enumerate(walks):
            left = set(range(len(rows)))
            for _,group in path:
                i = min(left,key=lambda j:(j-seed)%len(rows))
                need(set(group)==truth[i] and left.issuperset(group),"Incorrect island")
                left.difference_update(group)
            need(not left,"Incomplete route")
    for j,(depths,current) in enumerate(log):
        need(current==exact([r.x for r in rows[:j+1]]),"Streaming drift")
    return check_upper(rows,arms["balanced"],log)


def grade_readings(route,stress):
    """One canonical replay per condition. Islands are disjoint and order-free."""
    read = from_rows(list(chain.from_iterable(blocks())))
    panels = {key:dict(steps={"window":[],"full":[]},actions={}) for key in ("new","mixed")}
    cache = {}
    for _,members in route:
        if len(members)==1:
            continue
        ids = [2*i+s for i in members for s in (0,1)]
        old = sum(i<2*FIRST for i in ids)
        for key,group,s,off in (("mixed",ids,old,0),("new",ids[old:],0,2*FIRST)):
            if len(group)<3 or (key=="mixed" and not 0<s<len(group)):
                continue
            panel = panels[key]

            def address(t):
                v = tuple(group[i]-off for i in t)
                return v,rank(v,2*76-off,2*FIRST if s else 0)

            def ask(i,kind):
                q = group[i],kind
                if q not in cache:
                    cache[q] = read(*q)
                return cache[q]

            def trace(stage,t):
                panel["steps"][stage].append(address(t)[1])

            result = scan(len(group),ask,split=s,stress=stress,trace=trace)
            for action in result["warnings"]:
                triple,index = address(action["triple"])
                need(index not in panel["actions"],"Duplicate warning")
                panel["actions"][index] = dict(triple=triple,requests=action["requests"])
    out = dict(scalars=sum(COST[k] for _,k in cache))
    grade_gas(out,panels,stress)
    return out


def analyze(write):
    with Archive() as a:
        schedule,arms,log,last = forecast(a)
        seal = digest(encoded(schedule))
        print("Sealed schedules",seal,flush=True)
        # Only the checker now sees all four sites and the historical answers.
        rows = read_rows(a)
    upper = grade_routes(arms,log,rows)
    final = schedule["balanced"][0]
    earlier = load("lazy242.json")
    prior = load("stream242.json")["chronological"]["log"]
    need(schedule["policies"]["original"]["samples"]==
         [v["total"][1] for v in earlier["forecasts"]["cold"]["starts"]],"Old price drift")
    need([sum(d) for d,_ in log]==[sum(e["reads"] for e in prior[:j+1])
                                  for j in range(a.n)],"Changed arrival schedule")
    if write:
        from make_gap242 import build
        proof = build(rows,final,log[-1][0],last)
    else:
        proof = load("gap_witness242.json")
    lower = check_lower(rows,proof)
    print("Verified",upper,lower,flush=True)
    need(set(schedule["policies"]["balanced"]["samples"])=={lower["final"]["lower_bound"]},
         "Final gap open")
    need(len(schedule["online"])==lower["extra"]["lower_bound"],"Online gap open")
    gas = {}
    for stress in (False,True):
        label = "stress" if stress else "nominal"
        out = grade_readings(arms["balanced"][0],stress)
        need(out["scalars"]==earlier["gas"][label]["scalars"],"Changed gas budget")
        gas[label] = out
        print(label,out)
    need(seal==digest(encoded(schedule)),"Schedule changed during grading")
    result = dict(inputs=pins(*SRC),bounds=lower,certified=upper,gas=gas,
                  schedule=schedule,seal=seal,proof_sha256=digest(encoded(proof)))
    return proof,result


if __name__=="__main__":
    write = mode()
    proof,report = analyze(write)
    save("gap_witness242.json",encoded(proof),write)
    save("gap242.json",encoded(report),write)
