"""Independent counts for the public packets, including paired losses and billed copies.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
BASE = ("test","pairs","sparse","dense")


def get(stem):
    path = HERE/(stem+".holo")
    buf = path.read_bytes()
    if sha256(buf).hexdigest()!=path.with_suffix(".sha256").read_text().strip():
        raise ValueError(stem)
    return json.loads(buf)["geometry"]["coordinates"]


def panels(rows):
    sets = defaultdict(list)
    for r in rows:
        for key in ("all",r["domain"],"ordinary" if r["domain"] in BASE else "transfer"):
            sets[key].append(r)
    return sets


def replay_path(r,steps):
    a,b = r["anchor"],r["second"]
    seen = {tuple(sorted((a,b)))}
    visits = {a,b}
    total = Counter()
    for t,v in enumerate(steps):
        if v["a"]!=b or v["work"]>r["budget"] or v["work"]!=v.get("visits",0)+v.get("images",0):
            raise ValueError("bad step")
        total.update(steps=1)
        total.update({k:v.get(k,0) for k in ("work","images","events","labels","ok","spent")})
        if "transfer" not in v:
            if t!=len(steps)-1 or (v["ok"] and v["opening"]<r["physical"]):
                raise ValueError("stop")
            break
        c = v["opening"]
        edge = tuple(sorted((b,c)))
        if v["novel"]!=(edge not in seen) or v["instant"]!=(c==a) or v["new_site"]!=(c not in visits):
            raise ValueError("novelty")
        total.update(new=v["novel"],returns=v["instant"],sites=v["new_site"],edges=1)
        visits.add(c)
        seen.add(edge)
        a,b = b,c
    total.update(full=int(total["new"]==8))
    return total


def tally(rows):
    start = Counter()
    repair = defaultdict(Counter)
    walks = defaultdict(Counter)
    for r in rows:
        z = r["initial"]["work"]
        start.update(n=1,initial=z["ok"],fold=r["folded"]["work"]["ok"],visits=z["visits"],
                     labels=z["labels"],spent=z["exhausted"],events=r["initial"]["events"].get("events",0))
        if "arms" in r:
            if z["ok"]:
                raise ValueError("replacement")
            a = r["arms"]
            for name,y in a.items():
                if y["work"]>r["budget"] or y["work"]!=y.get("visits",0)+y.get("images",0):
                    raise ValueError("budget")
                repair[name].update({k:y.get(k,0) for k in
                                     ("ok","work","visits","images","events","labels","shifted","spent")})
                repair[name].update(wins=int(a["policy"]["ok"]>y["ok"]),
                                    losses=int(a["policy"]["ok"]<y["ok"]))
            if not a["policy"]["ok"]:
                v = a["reciprocal"]
                start.update(fallback=v["ok"],fallback_work=v["work"],fallback_labels=v["labels"])
        if "walks" in r:
            start.update(walks=1)
            for name,trajectory in r["walks"].items():
                out = replay_path(r,trajectory)
                target = sum(x.get("novel",0) for x in r["walks"]["policy"])
                walks[name].update(out)
                walks[name].update(wins=int(target>out["new"]),losses=int(target<out["new"]))
    return start,repair,walks


def display(name,rows):
    first,repairs,walks = tally(rows)
    if name not in ("all","ordinary","transfer"):
        print(name,*(first[k] for k in ("n","initial","fold","spent")),
              *(repairs[k]["ok"] for k in ("policy","pilot","forward","wide","reciprocal","blank","unfolded")),
              first["walks"],*(walks[k]["new"] for k in ("policy","blank","ban","tabu","random")))
        return
    print(name,dict(first))
    for group,collection,columns in (("repairs",repairs,"ok wins losses work images labels events spent"),
                                     ("walks",walks,"new sites steps returns full wins losses work images labels")):
        print(group,columns)
        for policy,t in collection.items():
            print(policy,*(t[k] for k in columns.split()))


def report():
    school = get("school68")
    trial = get("results68")
    history = get("history68")
    print("weights",school["study"],"proposals",
          len(set(t["id"] for b in school["history"] for t in b)))
    for r in history["rows"]:
        print("prior",r["name"],r["i"],[k for k,v in r["arms"].items() if v["ok"]])
    print("family n initial fold exhausted policy pilot forward wide reciprocal blank unfolded",
          "starts new erased ban tabu random")
    for name,rows in panels(trial["rows"]).items():
        display(name,rows)
    totals = dict(training=[b["work"] for b in school["bills"]],legacy=[history["costs"]],
                  trial=trial["costs"].values(),validation=[trial["audit"]])
    headings = ("solves","visits","images","labels","checks","map_labels","rank_labels","reverse_labels",
                "verified_events","verified_contacts","transport_events","transport_contacts")
    print("cost",*headings)
    for name,counts in totals.items():
        total = sum(map(Counter,counts),Counter())
        print(name,*(total[h] for h in headings))


if __name__=="__main__":
    report()
