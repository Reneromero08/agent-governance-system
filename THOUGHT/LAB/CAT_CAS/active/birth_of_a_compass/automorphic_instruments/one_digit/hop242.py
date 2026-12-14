"""Navigate the 76 levels without archived candidates, then grade against them.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh hop242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts by local queries
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import chain, islice
from statistics import median

from flint import ctx

from bound235 import load, pins
from compass_hop import Tape, Walker
from compass_window import COST, from_rows, scan
from forecast241 import C, L, H, T
from mera242 import estimate, ERR, FIRST
from peel227 import digest, encoded, mode, need, save
from replay_window import blocks, rank, validate

RADIUS = L+C*(H+ERR)
WIDTH = 2*RADIUS//C
SRC = ("hop242.py", "compass_hop.py", "mera242.py", "sample242.json",
       "forecast241.py", "forecast240.py", "bound235.json", "bound236.json",
       "compass_window.py", "replay_window.py", "low_wave239.json", "high_wave239.json",
       "extend240.json", "gas240.json", "first241.json", "gas242.json",
       "mera242.json", "window242.json", "screen242.json")


def wave_tape():
    obs = load("sample242.json")
    h = obs["heights"].index(14)
    seeds = [row["seed"] for row in obs["rows"]]
    need(len(seeds)==76 and list(map(float,seeds))==sorted(set(map(float,seeds))), "Levels")
    tape = Tape(len(seeds), FIRST, WIDTH)
    with ctx.workprec(192):
        for row in obs["rows"]:
            x, cap = estimate(row,h)
            need(cap < ERR/T and RADIUS < x*C and x < 4*T, "Unsafe mirror fold")
            tape.append(x)
    return seeds, tape


def discover(tape):
    """Record outputs for grading. No previous walk feeds another."""
    before = digest(tape.words)
    groups, starts = [], []
    with tape.ordered():
        n = tape.n
        cursor = Walker(tape)
        for lo,hi in cursor.walk():
            groups.append(dict(lo=lo, hi=hi, ids=[tape.level(i) for i in range(lo,hi+1)],
                               cuts=cursor.cuts))
        need(cursor.cuts == n-1, "Incomplete sweep")
        # Each fresh cursor discovers the seed's island first, then all others.
        for pos in range(n):
            w = Walker(tape)
            path = w.walk(pos)
            first = next(path)
            starts.append(dict(level=tape.level(pos), first=first, cuts=w.cuts, spans=w.tests))
            route = [first, *path]
            pivot = next(i for i,g in enumerate(groups) if g["lo"]<=pos<=g["hi"])
            need(route == [(g["lo"],g["hi"]) for g in groups[pivot:]+groups[:pivot]]
                 and w.cuts == n-1, "Skipped or repeated island")
        # Two diagnostic controls after navigation. Neither guides the walk.
        closed = {g["hi"] for g in groups[:-1]}
        bridges = [i for i in sorted(closed) if tape.x(i+1)-tape.x(i) <= WIDTH]
        misses = [i for i in range(n-1) if i not in closed and not any(
            tape.x(j+2)-tape.x(j) <= WIDTH and
            max(tape.level(k) for k in range(j,j+3)) >= FIRST
            for j in (i-1,i) if 0<=j<n-2)]
    need(digest(tape.words)==before, "Failed tape restoration")
    costs = [q["cuts"] for q in starts]
    return dict(groups=groups, starts=starts, cuts=cursor.cuts, joins=cursor.joins,
                spans=cursor.tests, targeted=[min(costs),median(costs),max(costs)],
                false_bridges=bridges, missed_crossings=misses, tape_sha256=before,
                tape_bytes=tape.words.itemsize*tape.n, width_ticks=WIDTH)


def service(tape, read, stress, seed_id=None):
    """Fresh walk. A named seed stops the reader after its own component."""
    panels = {name:dict(steps={"window":[], "full":[]}, actions={}) for name in ("new","mixed")}
    usage = dict.fromkeys(COST,0)
    events = []
    if seed_id is not None:
        need(0<=seed_id<tape.n, "Unknown level")
        word = tape.words[seed_id]
    with tape.ordered():
        w = Walker(tape)
        tour = w.walk() if seed_id is None else islice(w.walk(tape.locate(word)),1)
        for lo,hi in tour:
            if lo==hi:
                continue
            ids = sorted(2*tape.level(i)+s for i in range(lo,hi+1) for s in (0,1))
            old = sum(j<2*FIRST for j in ids)
            cache = {}
            event = dict(lo=lo, hi=hi, cuts=w.cuts, warnings=0, window=0, full=0)
            for name,rows,split in (("mixed",ids,old), ("new",ids[old:],0)):
                if len(rows)<3 or (name=="mixed" and not 0<split<len(rows)):
                    continue
                panel = panels[name]
                offset = 0 if split else 2*FIRST

                def ask(i,kind):
                    key = rows[i],kind
                    if key not in cache:
                        cache[key] = read(*key)
                        usage[kind] += 1
                    return cache[key]

                def expand(t):
                    triple = tuple(rows[i]-offset for i in t)
                    return triple, rank(triple,2*tape.n-offset,2*FIRST if split else 0)

                def trace(stage,t):
                    panel["steps"][stage].append(expand(t)[1])
                    event[stage] += 1

                local = scan(len(rows),ask,split=split,stress=stress,trace=trace)
                for d in local["warnings"]:
                    triple,key = expand(d["triple"])
                    need(key not in panel["actions"], "Repeated repair")
                    panel["actions"][key] = dict(triple=triple,requests=d["requests"])
                    event["warnings"] += 1
            event["scalars"] = sum(COST[k] for i,k in cache)
            events.append(event)
    total = sum(COST[k]*v for k,v in usage.items())
    need(total==sum(e["scalars"] for e in events), "Charge accounting")
    return dict(events=events, reads=usage, scalars=total, cuts=w.cuts), panels


def grade_graph(seeds, tape, route):
    """Independent connected components of the archived signed triple list."""
    ref = load("mera242.json")
    need(seeds==ref["seeds"] and [tape.x(i) for i in range(tape.n)]==ref["x_ticks"],
         "Different estimates")
    signed = {tuple(t) for t in ref["guard"]}
    triples = {tuple(i//2 for i in t) for t in signed}
    need(len(signed)==len(ref["guard"]) and
         signed=={tuple(2*i+s for i in t) for t in triples for s in (0,1)}, "Mirror copies")
    parts = [{i} for i in range(tape.n)]
    for a,b,c in triples:
        joint = parts[a] | parts[b] | parts[c]
        for i in joint:
            parts[i] = joint
    order = [x for g in route["groups"] for x in g["ids"]]
    need(sorted(order)==list(range(tape.n)), "Missing or repeated level")
    for g in route["groups"]:
        need(set(g["ids"])==parts[g["ids"][0]], "Wrong sweep membership")
    for q in route["starts"]:
        lo,hi = q["first"]
        need(set(order[lo:hi+1])==parts[q["level"]], "Wrong initial island")
    isolates = [i for i,p in enumerate(parts) if len(p)==1]
    sizes = [len(g["ids"]) for g in route["groups"] if g["lo"]!=g["hi"]]
    return dict(signed=len(signed),folded=len(triples),sizes=sizes,isolates=isolates,
                skipped_242=[i for i in isolates if i>=FIRST],starts=len(route["starts"]))


def grade_gas(output, panels, stress):
    frozen = load("window242.json")
    key = "stress" if stress else "nominal"
    output["baseline"] = frozen["usage"][key]["scalars"]
    output["ties"] = output["warnings"] = 0
    for name,actual in panels.items():
        tag = name+("_stress" if stress else "")
        ref = frozen["panels"]["242_"+tag]
        for stage,keys in actual["steps"].items():
            need(sorted(keys)==sorted(ref["steps"][stage]), "Changed "+stage)
        need(encoded({str(k):v for k,v in actual["actions"].items()})==encoded(ref["actions"]),
             "Different alarm or repair")
        # Reconstruct which observed messages actually needed a repair.
        tested = dict(actual,triples=ref["triples"])
        validate(tested,242,tag)
        output["ties"] += sum(tested["actual_questions"].values())
        output["warnings"] += len(actual["actions"])
    output["trace_sha256"] = digest(encoded(panels))


def run(write):
    seeds,tape = wave_tape()
    route = discover(tape)
    seal = digest(encoded(route))
    print("Sealed wave route",seal,route["cuts"],route["joins"],route["spans"],
          route["targeted"],flush=True)
    # Input adapter for the two replays. No access to the archived graph yet.
    reader = from_rows(list(chain.from_iterable(blocks())))
    trials = [service(tape,reader,s) for s in (False,True)]
    targets = {}
    for i,s in enumerate(seeds):
        if 43<=float(s)<44:
            out,local = service(tape,reader,False,i)
            targets[s] = out
            group = next(g for g in route["groups"] if i in g["ids"])
            need(len(out["events"])==1 and out["events"][0]["lo"]==group["lo"] and
                 out["events"][0]["hi"]==group["hi"], "Target endpoint")
            for key,panel in local.items():
                all_actions = trials[0][1][key]["actions"]
                offset = FIRST if key=="new" else 0
                relevant = {j:v for j,v in all_actions.items()
                            if any(k//2+offset in group["ids"] for k in v["triple"])}
                need(panel["actions"]==relevant, "Local repair")
    need(digest(tape.words)==route["tape_sha256"] and digest(encoded(route))==seal,
         "Changed tape or route")
    graph = grade_graph(seeds,tape,route)
    print("Verified against archive",graph)
    gas = {}
    for stress,(out,panels) in enumerate(trials):
        grade_gas(out,panels,stress)
        name = "stress" if stress else "nominal"
        gas[name] = out
        print(name, out["reads"], out["scalars"], out["baseline"], out["warnings"],
              out["ties"], [e["warnings"] for e in out["events"]])
    report = dict(inputs=pins(*SRC),route=route,route_sha256=seal,graph=graph,gas=gas,
                  targets=targets)
    save("hop242.json",encoded(report),write)


if __name__=="__main__":
    run(mode())
