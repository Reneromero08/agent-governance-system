"""Schedule the existing streaming reader. Seal each order before opening answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh arrival242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 schedule arrivals and certify all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from argparse import ArgumentParser
from collections import Counter, deque
from hashlib import sha256
from math import gcd
from statistics import median

from bound235 import load, pins
from check_arrival242 import frontier, moves, check_prefixes
from check_gap242 import read_rows, exact
from compass_lazy import borrow
from gap242 import SRC, grade_readings
from lazy242 import tags
from partial242 import Archive, FIRST, Meter, WIDTH
from peel227 import digest, encoded, need, save
from stream242 import Online

# Explicit hindsight upper-bound witnesses, separate from feedback.
# (level delayed, level to follow). Costs are measured, never assumed.
REPAIRS = ((6,62),(54,74),(3,50),(56,67))


def feedback(n,start,direction):
    """Choose from remaining labels. Only the size of the last answer enters."""
    need(0<=start<n and direction in (-1,1),"Bad starting position")
    deck = deque((start+direction*i)%n for i in range(n))

    def next_level(size):
        need(deck and size>=1,"Invalid feedback")
        deck.rotate(1-size)
        return deck.popleft()
    return next_level


def repair(n,count):
    need(0<=count<=len(REPAIRS),"Invalid delay count")
    delayed = dict(REPAIRS[:count])
    for i in range(n):
        if i not in delayed:
            yield i
        for j,after in delayed.items():
            if i==after:
                yield j


def fixed(order):
    it = iter(order)
    return lambda size:next(it)


def policies(n):
    # Full feedback and fixed-step controls. No query or cache shared.
    for direction in (1,-1):
        for i in range(n):
            yield ("feedback",i,direction),feedback(n,i,direction)
    for step in range(1,n):
        if gcd(n,step)==1:
            for i in range(n):
                yield ("stride",i,step),fixed([(i+step*j)%n for j in range(n)])
    for k in range(len(REPAIRS)+1):
        yield ("delay",k,0),fixed(repair(n,k))
    tail = [49,50,54,56]
    yield ("fixed_old",0,0),fixed([i for i in range(n) if i not in tail]+tail)


def observe(n,read,choose):
    arrived = set()

    def sensor(i,k):
        need(i in arrived,"Read ahead")
        return read(i,k)

    meter = Meter(sensor)
    log = []
    size = 1
    with borrow(tags(n)) as column:
        live = Online(column,WIDTH,meter.probe)
        for _ in range(n):
            i = choose(size)
            need(0<=i<n and i not in arrived,"Bad arrival")
            arrived.add(i)
            at = len(meter.calls)
            group,_ = live.add(i)
            size = len(group)
            calls = meter.calls[at:]
            need(calls and calls[0]==(i,1),"Uncharged arrival")
            # Only the arriving component can change. Log the full replacement.
            log.append((i,tuple(sorted(group)),calls))
        need(len(meter.calls)==len(set(meter.calls))==live.reader.price()[1],
             "Meter mismatch")
    return log


def final_groups(log):
    current = {}
    for _,members,_ in log:
        for i in members:
            current[i] = members
    return [current[i] for i in range(len(log)) if current[i][0]==i]


def price(log):
    return sum(len(calls) for _,_,calls in log)


def seal(logs):
    h = sha256()
    for key,log in logs.items():
        # Keys, sorted members and query pairs are ASCII strings and integers.
        h.update(repr((key,log)).encode("ascii")+b"\n")
    return h.hexdigest()


def check_members(log,incident):
    """Replay exact archived triples at the instant their last member arrives."""
    parts = {}
    for i,members,_ in log:
        need(i not in parts,"Repeated arrival")
        answer = {i}
        for j,k in incident[i]:
            if j in parts and k in parts:
                answer.update(parts[j],parts[k])
        need(answer==set(members),"Different archived component")
        for j in answer:
            parts[j] = answer
    need(len(parts)==len(incident),"Dropped an arrival")


def summarize(cases,floor):
    costs = {key:price(log) for key,log in cases.items()}
    return dict(trials=len(costs),histogram=dict(Counter(costs.values())),
                median=median(costs.values()),hits=[key[1:] for key,c in costs.items() if c==floor],
                scores_sha256=digest(encoded(list(costs.items()))))


def grade(rows,logs):
    previous = load("gap242.json")
    cert = frontier(rows,load("gap_witness242.json"))
    floor = cert["bounds"]["final"]["lower_bound"]
    need(cert["bounds"]==previous["bounds"],"Old lower bounds changed")
    ref = load("mera242.json")
    need(ref["seeds"]==[r.seed for r in rows] and ref["x_ticks"]==[r.x for r in rows],
         "Different wave inputs")
    # Grader only. The observer never sees any of these triples.
    incident = [[] for _ in rows]
    for t in sorted({tuple(sorted(i//2 for i in t)) for t in ref["guard"]}):
        need(len(set(t))==3,"Folded triple repeated a member")
        for i in t:
            incident[i].append(tuple(j for j in t if j!=i))
    final = exact([r.x for r in rows])
    expected = [tuple(sorted(g)) for j,g in enumerate(final) if j==min(g)]
    kept = {}
    for key,log in logs.items():
        check_members(log,incident)
        need(final_groups(log)==expected,"Final membership changed")
        kind,k,step = key
        need(price(log)>=floor,"Impossible cost")
        if kind=="delay":
            need(moves([i for i,_,_ in log])==k and price(log)==cert["lower"][k],
                 "Reordering bound still open")
        if kind=="fixed_old":
            need([i for i,_,_ in log[:FIRST]]==list(range(FIRST)) and
                 price(log)==cert["fixed_old"],"Old prefix bound still open")
        if kind in ("delay","fixed_old") or price(log)==floor:
            depths = check_prefixes(rows,log)
            kept["_".join(map(str,key))] = dict(price=sum(depths),depths=depths,log=log)
    need([list(q) for _,_,calls in logs["delay",0,0] for q in calls]==
         previous["schedule"]["online"],"Original spectral queries changed")
    controls = {kind:summarize({k:v for k,v in logs.items() if k[0]==kind},floor)
                for kind in ("feedback","stride")}
    need(controls["feedback"]["hits"],"No successful online rule")
    print("Sealed runs",len(logs),"integer replays",len(kept),flush=True)
    print("Move minima",cert["lower"],"fixed old",cert["fixed_old"])
    for kind,c in controls.items():
        print(kind,c["trials"],c["median"],c["hits"])
    # Every final map is identical. Replay its disjoint signed components
    # once per condition in the same canonical order used by GAP242.
    groups = final_groups(logs[("feedback",*controls["feedback"]["hits"][0])])
    route = [(None,g) for g in groups]
    gas = {key:grade_readings(route,stress)
           for key,stress in (("nominal",False),("stress",True))}
    need(gas==previous["gas"],"Gas replay changed")
    print("Gas",gas,flush=True)
    return dict(certificate=cert,controls=controls,runs=kept,groups=groups,
                prefixes=len(rows)*len(logs),integer_prefixes=len(rows)*len(kept),gas=gas)


def run(write):
    with Archive() as a:
        logs = {key:observe(a.n,a.read,choose) for key,choose in policies(a.n)}
        snapshot = seal(logs)
        print("Sealed schedules and requests",snapshot,flush=True)
        rows = read_rows(a)
    result = grade(rows,logs)
    need(snapshot==seal(logs),"Logs changed during grading")
    result.update(seal=snapshot,inputs=pins("arrival242.py","check_arrival242.py",
                                            "gap_witness242.json","gap242.json",*SRC))
    save("arrival242.json",encoded(result),write)


def main():
    parser = ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--write",action="store_true")
    command.add_argument("--check",action="store_true")
    command.add_argument("--feedback",nargs=2,type=int,metavar=("START","DIRECTION"))
    command.add_argument("--delay",type=int,choices=range(len(REPAIRS)+1))
    args = parser.parse_args()
    if args.check or args.write:
        run(args.write)
        return
    # Run just one policy, without any answer files, panel search or grader.
    with Archive() as a:
        choose = (feedback(a.n,*args.feedback) if args.feedback else
                  fixed(repair(a.n,args.delay)))
        log = observe(a.n,a.read,choose)
    print(encoded(dict(samples=price(log),arrivals=[i for i,_,_ in log],
                       groups=final_groups(log),trace_sha256=digest(encoded(log)))).decode())


if __name__=="__main__":
    main()
