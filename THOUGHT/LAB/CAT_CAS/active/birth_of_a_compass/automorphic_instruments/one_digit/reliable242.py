"""Can a prior-independent or coarse-calibrated rule avoid selecting a phase?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reliable242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the cost of island recovery without selecting a winning start
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
from random import Random
from statistics import mean,median

from arrival242 import feedback, fixed, price, final_groups
from check_arrival242 import check_prefixes
from check_reliable242 import prove, PrefixAudit
from trace_order242 import Grade, pack, unpack, seal
from bound235 import load, pins
from check_gap242 import read_rows
from compass_reliable import Planner, calibrate, run_live
from gap242 import SRC, grade_readings
from partial242 import Archive, FIRST
from peel227 import digest, encoded, need, save

PLAN = "28ad5dcdc31b85a00ebacce6d282c50db4bb5f6112a163feb620927780ad6983"


def ring(n,start,direction):
    return [(start+k*direction)%n for k in range(n)]


def trials(n,planner):
    rng = Random(242)
    for direction in (1,-1):
        for start in range(n):
            request = ring(n,start,direction)
            order,failed = planner.arrange(request)
            for key,closest in (("cold",False),("cold_close",True)):
                yield key,request[:2],feedback(n,start,direction),closest,[]
            for key,closest in (("planned",False),("planned_close",True)):
                yield key,request[:2],fixed(order),closest,failed

            # Names can change within roles. Resolve the underlying ID only
            # after choosing the next name, unless the plan was remapped.
            labels = rng.sample(range(FIRST),FIRST)+rng.sample(range(FIRST,n),n-FIRST)
            changed = [labels[i] for i in request]
            cold = feedback(n,start,direction)
            yield "shuffled_cold",changed[:2],lambda size:labels[cold(size)],True,[]
            yield "stale",changed[:2],fixed([labels[i] for i in order]),True,failed
            matched,rejected = planner.arrange(changed)
            yield "matched",changed[:2],fixed(matched),True,rejected

    for i in range(n):
        for j in range(n):
            if i==j:
                continue
            request = [i]+[k for k in ring(n,j,1) if k!=i]
            order,failed = planner.arrange(request)
            yield "pairs",[i,j],fixed(order),True,failed


def choose_second(request,planner):
    """Keep the first ID. Rotate the unobserved tail until a plan exists."""
    for skipped in range(len(request)-1):
        wanted = request[:1]+request[1+skipped:]+request[1:1+skipped]
        order,failed = planner.arrange(wanted)
        if not failed:
            return order,skipped
    raise ValueError("No feasible second choice")


def reroutes(n,planner):
    # Follow-up only. Keep the frozen arms and their loss counts unchanged.
    rng = Random(242)
    for direction in (1,-1):
        for start in range(n):
            labels = rng.sample(range(FIRST),FIRST)+rng.sample(range(FIRST,n),n-FIRST)
            changed = [labels[i] for i in ring(n,start,direction)]
            order,skipped = choose_second(changed,planner)
            if skipped:
                yield "flex_matched",changed[:2],order,skipped
    for i in range(n):
        for j in range(n):
            if i==j:
                continue
            request = [i]+[k for k in ring(n,j,1) if k!=i]
            order,skipped = choose_second(request,planner)
            if skipped:
                yield "flex_pairs",request[:2],order,skipped


def collect(a,rules):
    # A separate meter in every run. No reference data until all are sealed.
    planner = Planner(rules)
    logs = []
    for key,prefix,choose,closest,failed in trials(a.n,planner):
        log = run_live(a.n,a.read,choose,closest)
        need([i for i,_,_ in log[:2]]==prefix,"Did not honor first two levels")
        logs.append((key,prefix,failed,pack(log)))
    rerouted = []
    for key,prefix,order,skipped in reroutes(a.n,planner):
        log = run_live(a.n,a.read,fixed(order),True)
        need(order[0]==prefix[0] and order[1]!=prefix[1],"Did not keep the start")
        rerouted.append((key,prefix,[skipped],pack(log)))
    return logs,rerouted


def summarize(c):
    return dict(trials=len(c),hits=c.count(94),minimum=min(c),median=median(c),
                mean=mean(c),maximum=max(c),histogram=dict(Counter(c)),costs=bytes(c).hex())


def grade(rows,rules,logs,rerouted):
    judge = Grade()
    need([r.x for r in rows]==judge.xs,"Archive drift")
    audit = PrefixAudit(rows)
    proof = prove(rows,load("gap_witness242.json"),rules)
    floor = proof["final"]
    need(floor==94,"Final cost changed")
    by,failed,loss,reruns = {},{},{},{}
    replay = 0
    for key,prefix,detail,raw in logs+rerouted:
        log = list(unpack(raw))
        cost = judge.cost(log)
        need(floor<=cost==audit.check(log),"Inconsistent price")
        if key=="planned_close" or key.startswith("flex_") or (key=="pairs" and cost>floor):
            need(sum(check_prefixes(rows,log))==cost,"Independent bound disagreement")
            replay += len(log)
        if key.startswith("flex_"):
            original = key[5:]
            need(tuple(prefix) in failed[original],"Unexpected retry")
            revised = reruns.setdefault(original,{})
            need(tuple(prefix) not in revised,"Repeated retry")
            revised[tuple(prefix)] = dict(proposal=prefix,second=log[1][0],
                                           skipped=detail[0],price=cost)
        else:
            by.setdefault(key,[]).append(cost)
            if detail:
                failed.setdefault(key,set()).add(tuple(prefix))
            if key in ("matched","pairs") and cost!=floor:
                loss.setdefault(key,{})[tuple(prefix)] = cost
    fixed = {p for b in proof["fixed"] for pair in b["stuck"] for p in permutations(pair)}
    free = {p for b in proof["free"] for pair in b["stuck"] for p in permutations(pair)}
    need(free<=fixed==set(loss["pairs"]),"Gap between proof and observed misses")
    need(len(by["pairs"])==len(rows)*(len(rows)-1),"Missing first pair")
    flexible = {}
    for key in ("matched","pairs"):
        need(set(reruns[key])==failed[key]==set(loss[key]),"Unaccounted fallback")
        changes = list(reruns[key].values())
        flexible[key] = dict(trials=len(by[key]),hits=by[key].count(floor)+
                             sum(v["price"]==floor for v in changes),changes=changes)
    stats = {name:summarize(c) for name,c in by.items()}
    prior = load("arrival242.json")["controls"]["feedback"]
    hist = {int(k):v for k,v in prior["histogram"].items()}
    keys = [("feedback",i,d) for d in (1,-1) for i in range(len(rows))]
    need(stats["cold"]["histogram"]==hist and
         digest(encoded(list(zip(keys,by["cold"],strict=True))))==prior["scores_sha256"],
         "Different original feedback")
    for name,s in stats.items():
        print(name,s["hits"],"/",s["trials"],"median",s["median"],"mean",s["mean"])
    print("Certified blocked pairs",len(fixed),"free site order",len(free))
    for key,summary in flexible.items():
        print("Flexible",key,summary["hits"],"/",summary["trials"])
    # Every result was compared by membership, so the disjoint gas replay
    # needs to run only once per condition on the common output.
    exemplar = next(list(unpack(raw)) for key,_,_,raw in logs if key=="planned_close")
    route = [(None,ids) for ids in final_groups(exemplar)]
    gas = {name:grade_readings(route,stress)
           for name,stress in (("nominal",False),("stress",True))}
    need(gas==load("gap242.json")["gas"],"Gas results changed")
    print("Independent full rebuilds",replay,"gas",gas,flush=True)
    misses = {key:[[i,j,c] for (i,j),c in sorted(items.items())] for key,items in loss.items()}
    return dict(proof=proof,arms=stats,flexible=flexible,misses=misses,
                gas=gas,integer_prefixes=(len(logs)+len(rerouted))*len(rows),
                rebuilt_prefixes=replay,first_planned_trace=exemplar)


def run(write):
    need(pins("RELIABLE_PLAN242.md")["RELIABLE_PLAN242.md"]==PLAN,"Protocol drift")
    with Archive() as a:
        rules,training = calibrate(a.n,a.read)
    prior = encoded(rules)
    print("Coarse pass",training,digest(prior),flush=True)
    with Archive() as a:
        logs,rerouted = collect(a,rules)
        snapshot = seal(logs)
        extra = seal(rerouted)
        print("Sealed",snapshot,extra,flush=True)
        rows = read_rows(a)
    result = grade(rows,rules,logs,rerouted)
    need(snapshot==seal(logs) and extra==seal(rerouted) and prior==encoded(rules),
         "Schedule or prior changed during grading")
    result.update(seal=snapshot,reroute_seal=extra,calibration=training,
                  prior_sha256=digest(prior),
                  inputs=pins("RELIABLE_PLAN242.md","reliable242.py","check_reliable242.py",
                              "compass_reliable.py","trace_order242.py","arrival242.py",
                              "arrival242.json","check_arrival242.py","gap_witness242.json",
                              "gap242.json",*SRC))
    save("relations242.json",prior,write)
    save("reliable242.json",encoded(result),write)


def main():
    parser = ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--write",action="store_true")
    cmd.add_argument("--check",action="store_true")
    cmd.add_argument("--propose",nargs=2,type=int,metavar=("FIRST","SECOND"))
    args = parser.parse_args()
    if not args.propose:
        run(args.write)
        return
    # A single live deployment. Read the saved Boolean relations only.
    planner = Planner(load("relations242.json"))
    i,j = args.propose
    with Archive() as a:
        need(i!=j and 0<=i<a.n and 0<=j<a.n,"Two distinct IDs required")
        request = [i]+[k for k in ring(a.n,j,1) if k!=i]
        order,skipped = choose_second(request,planner)
        log = run_live(a.n,a.read,fixed(order),True)
    print(encoded(dict(proposed=[i,j],accepted=order[:2],postponed=skipped,
                       prior_samples=76,live_samples=price(log),groups=final_groups(log),
                       trace_sha256=digest(encoded(log)))).decode())


if __name__=="__main__":
    main()
