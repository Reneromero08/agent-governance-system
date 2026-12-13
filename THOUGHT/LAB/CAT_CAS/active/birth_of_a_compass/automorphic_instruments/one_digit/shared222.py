"""Choose two shared readings for each packet before the independent wave is available.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh shared222.py freeze --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter, defaultdict
from itertools import combinations
import json

from band222 import SEALED, options, path, preflight, prior, require, route

SRC = ("shared222.py","radius220.py","ask220.py","decide220.py","deliver220.py",
       "theory218.py","choose188.py","radius.json")
ARMS = ("proposal","high")


def select(job):
    i,orders = job
    lists = [q["proposal"] for q in orders]
    require(lists and all(x==sorted(set(x)) and len(x)<=2 and set(x)<=set(range(7))
                          for x in lists),"Bad proposals")
    scores = []
    for pair in combinations(range(7),2):
        whole = sum(set(x)<=set(pair) for x in lists)
        entries = sum(j in pair for x in lists for j in x)
        scores.append(dict(sites=list(pair),whole=whole,entries=entries))
    chosen = min(scores,key=lambda r:(-r["whole"],-r["entries"],r["sites"]))
    return dict(packet=i,endpoints=[q["p"] for q in orders],proposal=chosen["sites"],high=[5,6],scores=scores)


def expand(groups,orders):
    lookup = {r["packet"]:r for r in groups}
    require(len(groups)==len(lookup) and [(r["packet"],p) for r in groups for p in r["endpoints"]]==
            [(q["packet"],q["p"]) for q in orders],"Question inventory")
    return [dict(q,**{a:lookup[q["packet"]][a] for a in ARMS}) for q in orders]


def freeze(args):
    from choose188 import blind_map
    from ask220 import LABELS, cost
    preflight(args.write)
    prior.committed(*prior.SEALED,"radius")
    src = prior.pins(*SRC)
    orders = prior.check("radius.json")["orders"]
    grouped = defaultdict(list)
    for q in orders:
        grouped[q["packet"]].append(q)
    groups = blind_map(select,sorted(grouped.items()),args)
    new = expand(groups,orders)
    costs = {a:cost(new,a) for a in ARMS}
    require(all(v["unique"]==2*len(groups) and v["total"]==2*len(new) for v in costs.values()),"Unequal costs")
    print("Packets",len(groups),"charged per method",2*len(groups),"endpoints",len(new),
          "pairs",Counter(tuple(r["proposal"]) for r in groups))
    prior.finish("shared.json",src,args.write,groups=groups,orders=new,costs=costs,labels=LABELS,
                 scope="Two sites per packet per arm at the frozen stress levels. No cross-packet borrowing.")


def deliver(args):
    from deliver220 import extract
    names = ("direct","midpoint_matches","midpoint_fourths","waves","shared")
    prior.committed(*SEALED,*names)
    src = prior.pins(*SRC,*(n+".json" for n in names))
    groups = prior.check("shared.json")["groups"]
    forms = prior.check("waves.json")["forms"]
    pairs = prior.check("midpoint_matches.json")["matches"]["fixed"]["pairs"]
    assignment = {j:forms[b]["index"] for b,j in pairs}
    direct = prior.check("direct.json")["forms"]
    refs = {r["index"]:r["ratios"] for r in direct}
    require(len(assignment)==len(pairs)==len(set(assignment.values())) and
            len(refs)==len(direct)==len(forms) and set(refs)=={f["index"] for f in forms},"Assignment")
    for arm in ARMS if args.write else reversed(ARMS):
        rows = []
        for g in groups if args.write else reversed(groups):
            response = extract(dict(g,p=None),arm,assignment,refs)
            response.pop("p")
            rows.append(response)
        if not args.write:
            rows.reverse()
        print(arm,"sites delivered",sum(len(r["values"]) for r in rows))
        prior.finish("shared_reply_"+arm+".json",src,args.write,rows=rows,arm=arm,
                     scope="A single copy of the two purchased sites per matched packet, both meshes.")


def respond(args):
    from choose188 import blind_map
    from radius220 import bank, item, decide, SRC as BASE
    prior.committed(*SEALED)
    schedule = prior.check("shared.json")
    cases = bank()
    orders = expand(schedule["groups"],prior.check("radius.json")["orders"])
    require(orders==schedule["orders"],"Schedule drift")
    for arm in ARMS if args.write else reversed(ARMS):
        name = "shared_reply_"+arm+".json"
        # Only read this reply, never traverse its reference dependencies.
        data = json.loads(prior.frozen(path(name)))
        require(data["arm"]==arm and [r["packet"] for r in data["rows"]]==
                [g["packet"] for g in schedule["groups"]],"Crossed replies")
        by_id = {r["packet"]:r for r in data["rows"]}
        jobs = [item(q,arm,dict(by_id[q["packet"]],p=q["p"]),cases[q["packet"]]) for q in orders]
        src = prior.pins(*SRC,*BASE,"shared.json",name)
        out = blind_map(decide,jobs,args)
        print(arm,Counter(o["status"] for o in out))
        prior.finish("shared_decisions_"+arm+".json",src,args.write,rows=out,arm=arm,
                     scope="Reuse this packet's pair across stress endpoints. Each endpoint retains its own radii.")


if __name__=="__main__":
    stages = dict(freeze=freeze,deliver=deliver,respond=respond)
    args = options(__doc__,tuple(stages))
    require(1<=args.workers<=4,"Worker limit")
    with route():
        stages[args.stage](args)
