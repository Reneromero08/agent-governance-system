"""Unsorted discovery with metered scalar access and a Gen-4 comparator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh lazy242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts without ordering the estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter
from itertools import chain, combinations
from math import fsum,sqrt
from statistics import median

from bound235 import load,pins
from compass_lazy import Local, Directory, borrow
from compass_window import COST, from_rows, scan
from gen4_242 import benchmark, FILES
from hop242 import WIDTH, FIRST, grade_gas
from partial242 import Archive, Meter, ORDER, EPS, NOISE, template, envelope
from offset242 import offsets
from peel227 import encoded, mode, need, save, digest
from replay_window import blocks, rank

SRC = ("compass_lazy.py","partial242.py","offset242.py","offset242.json","gen4_242.py",
       "lazy242.py","hop242.py","sample242.json","mera242.json","mera242.py",
       "bound235.json","bound236.json","forecast240.py","forecast241.py",
       "compass_window.py","replay_window.py","window242.json","screen242.json",
       "low_wave239.json","high_wave239.json","extend240.json","gas240.json",
       "first241.json","gas242.json")


def stats(items):
    return [min(items),median(items),max(items)] if items else []


def tags(n):
    return bytearray(i>=FIRST for i in range(n))


def index(a):
    setup = Meter(a.read)
    directory = Directory(setup.probe,a.n,WIDTH)
    need(setup.calls==[(i,1) for i in range(a.n)], "Hidden setup reads")
    return directory,[setup.prefix[i][0] for i in range(a.n)]


def tours(a, directory=None, headers=None):
    """Record every first answer and a digest of every full walk."""
    queries, walks = [], []
    for seed in range(a.n):
        m = Meter(a.read,headers)
        with borrow(tags(a.n)) as column:
            w = Local(column,WIDTH,m.probe,directory)
            path = w.hop(seed)
            members = next(path)
            first = dict(seed=seed,ids=sorted(members),price=w.price(),
                         calls=len(m.calls),link=w.first_link)
            queries.append(first)
            route = [first["ids"]]
            log = [dict(ids=route[0],price=w.price())]
            for group in path:
                route.append(sorted(group))
                log.append(dict(ids=route[-1],price=w.price()))
            need(w.price()[1]==len(m.calls)+(a.n if headers else 0), "Charge mismatch")
            need(len(m.calls)==len(set(m.calls)), "Repeated read")
            first["total"] = w.price()
            first["refined"] = {str(i):d for i,d in w.depth.items() if d>1}
            walks.append(route)
            if seed==0:
                base = dict(events=log,depths=[w.depth[i] for i in range(a.n)],
                            requests=m.calls)
    active = [q for q in queries if len(q["ids"])>1]
    early = [q["link"]["price"][0] for q in active if q["link"] is not None]
    report = dict(starts=queries,early=len(early),early_touches=stats(early),base=base,
                  prefinal=sum(v<a.n for v in early),walks_sha256=digest(encoded(walks)),
                  all_calls=stats([q["calls"] for q in queries]),
                  active_calls=stats([q["calls"] for q in active]),
                  active_ids=stats([q["price"][0] for q in active]),
                  all_ids=stats([q["price"][0] for q in queries]),
                  all_tours=stats([q["total"][1] for q in queries]),
                  all_full=stats([q["total"][2] for q in queries]))
    return report,walks


def gas_walk(a,stress):
    """Buy gas only after the walker returns each whole component."""
    read = from_rows(list(chain.from_iterable(blocks())))
    panels = {g:dict(steps={"window":[],"full":[]},actions={}) for g in ("new","mixed")}
    m = Meter(a.read)
    records = []
    with borrow(tags(a.n)) as column:
        w = Local(column,WIDTH,m.probe)
        for island in w.hop(0):
            if len(island)==1:
                continue
            # Local gas reader needs chronological lift labels.
            ids = [j for j in range(2*a.n) if j//2 in island]
            old = sum(j<2*FIRST for j in ids)
            cache = {}
            hits = 0
            for key,rows,s,off in (("mixed",ids,old,0),("new",ids[old:],0,2*FIRST)):
                if len(rows)<3 or (key=="mixed" and not 0<s<len(rows)):
                    continue
                panel = panels[key]

                def ask(i,kind):
                    z = rows[i],kind
                    if z not in cache:
                        cache[z] = read(*z)
                    return cache[z]

                def expand(t):
                    full = tuple(rows[j]-off for j in t)
                    return full,rank(full,2*a.n-off,2*FIRST if s else 0)

                def trace(step,t):
                    panel["steps"][step].append(expand(t)[1])

                result = scan(len(rows),ask,split=s,stress=stress,trace=trace)
                for d in result["warnings"]:
                    t,j = expand(d["triple"])
                    need(j not in panel["actions"], "Repeated alarm")
                    panel["actions"][j] = dict(triple=t,requests=d["requests"])
                    hits += 1
            records.append(dict(seed=min(island),wave=w.price()[1],size=len(island),
                                alarms=hits,gas=sum(COST[k] for _,k in cache)))
    return dict(events=records,scalars=sum(e["gas"] for e in records)), panels


def projection_check(a,ref):
    """After sealing, check every prefix against independent stored projections."""
    residuals = []
    for i in range(a.n):
        seed = ref["seeds"][i]
        b = template(seed)
        data = []
        for k in range(4):
            s,v = a.read(i,k)
            need(seed==s,"Seed address")
            data.append(v)
            lo,hi = envelope(seed,data)
            need(lo<=ref["x_ticks"][i]<=hi, "Interval missed the full projection")
        q = [v/100000 for v in data]
        alpha = fsum(b[k]*v for k,v in zip(ORDER,q))/fsum(v*v for v in b)
        norm = sqrt(fsum(v*v for v in q))
        resid = sqrt(fsum((v-alpha*b[k])**2 for k,v in zip(ORDER,q)))
        need(resid<=EPS*norm+NOISE, "Residual exceeded conditional bound")
        residuals.append(resid/norm)
    return dict(prefixes=4*a.n,max_relative=format(max(residuals),".9g"))


def completions(ref,triples,groups):
    """An unseen outside row can join an existing island. No new eigenstates."""
    count = 0
    for g in groups:
        if len(g)==1:
            continue
        t = next(t for t in triples if set(t)<=g)
        i,j = t[0],t[-1]
        need(j>=FIRST, "Missing 242 member")
        x,y = ref["x_ticks"][i],ref["x_ticks"][j]
        for k,seed in enumerate(ref["seeds"]):
            if k in g:
                continue
            # Quantize the pure leading mode at the midpoint of this pair.
            # Its residual is at most the packed vector rounding radius.
            b = template(seed)
            data = [round(b[p]*(x+y)*1e-7/4) for p in ORDER]
            z,_ = envelope(seed,data)
            need(max(x,y,z)-min(x,y,z)<=WIDTH, "No alternative link")
            count += 1
    return count


def single_site_witnesses(a,ref,triples,parts):
    """Vary one packed reading at a time under the stronger raw residual bound."""
    xs = ref["x_ticks"]
    witnesses = []
    for i,seed in enumerate(ref["seeds"]):
        b = template(seed)
        norm = fsum(x*x for x in b)
        raw = [a.read(i,k)[1] for k in range(4)]
        rest = [t for t in triples if i not in t]

        def close(z):
            return [j for j,x in enumerate(xs) if j!=i and abs(z-x)<=WIDTH]

        def changes(near):
            # Only triples incident on i can change. Rebuild with direct
            # diameter tests on the altered neighborhood, then close transitively.
            incident = [(i,j,k) for j,k in combinations(near,2)
                        if max(i,k)>=FIRST and abs(xs[j]-xs[k])<=WIDTH]
            connected = [{j} for j in range(a.n)]
            for p,q,r in chain(rest,incident):
                joint = connected[p]|connected[q]|connected[r]
                for j in joint:
                    connected[j] = joint
            return next((j for j in range(a.n) if parts[j]!=connected[j]),None)

        for k in range(4):
            best = None
            for sign in (-1,1):
                previous = close(xs[i])
                altered = raw.copy()
                for delta in range(1,1001):
                    altered[k] = raw[k]+sign*delta
                    alpha = fsum(u*b[h] for u,h in zip(altered,ORDER))/norm
                    err = sqrt(fsum((u-alpha*b[h])**2 for u,h in zip(altered,ORDER))
                               /fsum(u*u for u in altered))
                    if err>EPS:
                        break
                    z,_ = envelope(seed,altered)
                    near = close(z)
                    if near==previous:
                        continue
                    previous = near
                    affected = changes(near)
                    if affected is not None:
                        if best is None or delta<abs(best["delta"]):
                            best = dict(level=i,site=ORDER[k],delta=sign*delta,changed=affected,
                                        relative=format(err,".9g"),ticks=z)
                        break
            if best:
                witnesses.append(best)
    return witnesses


def verify(a, routes, snapshots, pairs, adjacency):
    need(offsets()==load("offset242.json"), "Different source or file layout")
    ref = load("mera242.json")
    checked = projection_check(a,ref)
    triples = {tuple(i//2 for i in t) for t in ref["guard"]}
    need({tuple(2*i+s for i in t) for t in triples for s in (0,1)}
         ==set(map(tuple,ref["guard"])), "Changed mirror family")
    parts = [{i} for i in range(a.n)]
    links = [set() for _ in range(a.n)]
    for i,j,k in triples:
        joined = parts[i]|parts[j]|parts[k]
        for u in (i,j,k):
            links[u].update({i,j,k}-{u})
        for u in joined:
            parts[u] = joined
    components = [g for i,g in enumerate(parts) if i==min(g)]
    for key,walks in routes.items():
        for seed,path in enumerate(walks):
            remaining = set(range(a.n))
            for g in path:
                need(remaining,"Repeated component")
                i = min(remaining,key=lambda j:(j-seed)%a.n)
                need(set(g)==parts[i] and set(g)<=remaining, "Incorrect hop")
                remaining.difference_update(g)
            need(not remaining, "Incomplete walk")
            first = snapshots[key]["starts"][seed]
            if first["link"]:
                need(tuple(sorted(first["link"]["ids"])) in triples,"Spurious early link")
    need(set(adjacency)==set(range(a.n)) and all(set(v)==links[k] for k,v in adjacency.items()),
         "Gen-4 got different neighbors")
    checked.update(islands=sum(len(g)>1 for g in components),isolates=sum(len(g)==1 for g in components),
                   completions=completions(ref,triples,components),trials=2*a.n)
    checked["witnesses"] = single_site_witnesses(a,ref,triples,parts)
    required = Counter(z["level"] for z in checked["witnesses"])
    checked["lower_bound"] = a.n+sum(k-1 for k in required.values())
    for visit in snapshots.values():
        for q in visit["starts"]:
            need(q["total"][0]==a.n and
                 all(z["site"] in ORDER[:q["refined"].get(str(z["level"]),1)]
                     for z in checked["witnesses"]), "Skipped an essential observation")
    results = {}
    for label,positive in (("connected",True),("disconnected",False)):
        examples = [p for p in pairs if (p["t"] in parts[p["s"]])==positive]
        results[label] = dict(count=len(examples),correct=sum(p["found"]==positive for p in examples),
                              gen4_rows=stats([p["rows"] for p in examples]),
                              gen4_wave=stats([p["wave"][1] for p in examples]),
                              gen4_full=stats([p["wave"][2] for p in examples]))
        for name,info in snapshots.items():
            queries = [info["starts"][p["s"]] for p in examples]
            need(all((p["t"] in q["ids"])==positive for p,q in zip(examples,queries)), "Pair drift")
            results[label][name] = stats([q["calls"] for q in queries])
            results[label][name+"_touched"] = stats([q["price"][0] for q in queries])
    return checked,results


def run(write):
    forecasts,paths = {},{}
    with Archive() as a:
        forecasts["cold"],paths["cold"] = tours(a)
        directory,headers = index(a)
        forecasts["indexed"],paths["indexed"] = tours(a,directory,headers)
        for label,data in forecasts.items():
            print(label,{k:v for k,v in data.items() if k not in ("starts","base")})
            print("First tour",Counter(data["base"]["depths"]))
        seal = digest(encoded(forecasts))
        print("Wave routes sealed",seal,flush=True)
        pairs,adjacency = benchmark(a)
        trials = [gas_walk(a,stress) for stress in (False,True)]
        checked,results = verify(a,paths,forecasts,pairs,adjacency)
        print({k:v for k,v in checked.items() if k!="witnesses"},results,flush=True)
        print("Mandatory sites by level",Counter(z["level"] for z in checked["witnesses"]))
        need(seal==digest(encoded(forecasts)),"Routes changed")
    gas = {}
    for stress,(out,panels) in enumerate(trials):
        grade_gas(out,panels,stress)
        gas["stress" if stress else "nominal"] = out
        print(out["scalars"],out["warnings"],out["ties"])
    report = dict(inputs=pins(*SRC),forecasts=forecasts,seal=seal,checks=checked,gas=gas,
                  gen4=dict(sources=FILES,summary=results,queries=pairs))
    save("lazy242.json",encoded(report),write)


if __name__=="__main__":
    run(mode())
