"""Independent totals from the sealed audit, without rebuilding the planner.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent


def get(stem):
    path = HERE/(stem+".holo")
    buf = path.read_bytes()
    if sha256(buf).hexdigest()!=path.with_suffix(".sha256").read_text().strip():
        raise ValueError(stem)
    return json.loads(buf)["geometry"]["coordinates"]


def pick(data):
    def key(i):
        wins,visits,labels = map(sum,zip(*(row[i] for row in data),strict=True))
        return -wins,visits,labels,i
    return min(range(len(data[0])),key=key)


def lessons(t):
    for name,b in t["bank"].items():
        data = t["data"][name]
        arm = t["study"]["arms"][name]
        if pick(data)!=arm["arm"]:
            raise ValueError("rank mismatch")
        stability = Counter(pick(data[:i]+data[i+1:]) for i in range(len(data)))
        print(name,b["available"],len(data),arm["weights"],arm["stats"][arm["arm"]],
              "delete one",dict(stability))


def pairs(r):
    attempts = r["attempts"]
    for name,x in r["arms"].items():
        i = x["index"]
        z = attempts[i]["work"] if i>=0 else Counter()
        if x["score"]!=[z["ok"],z["visits"],z["labels"]+x["prep"]]:
            raise ValueError("attempt mismatch")
        yield name,x["score"]


def tally(rows):
    out = Counter()
    for row in rows:
        first = row["first"]["work"]
        out.update(cases=1,initial=first["ok"],visits=first["visits"],labels=first["labels"],
                   spent=first["exhausted"])
        if first["ok"]:
            if "retry" in row:
                raise ValueError("replacing success")
            continue
        r = row["retry"]
        yes = r["arms"]["mirror"]["score"][0]
        for name,(ok,v,w) in pairs(r):
            out.update({name:ok,name+"_wins":int(yes>ok),name+"_losses":int(yes<ok),
                        name+"_v":v,name+"_w":w})
        if "child" in r:
            c = r["child"]
            out.update(children=1,hard=1-c["parent"]["work"]["ok"],
                       returns=int(c["ref"]==row.get("source")))
    return out


def panels(result):
    bins = defaultdict(list)
    for r in result["rows"]:
        d = r["domain"]
        bins[d].append(r)
        bins["all"].append(r)
        if "exchange" in r:
            bins[d+"_exchange"].append(r["exchange"])
            bins["exchange"].append(r["exchange"])
    return bins


def table(name,rows,detail):
    x = tally(rows)
    print(name,*(x[k] for k in ("cases","initial","spent","mirror","ordinary","forward",
                               "wide","base","balanced","spread","peak","scarcity","backward",
                               "shuffled")),sum(x["random"+str(i)] for i in range(4))/4,
          x["children"],x["hard"],x["returns"])
    if detail:
        print("  initial",x["visits"],x["labels"])
        for h in next(r["retry"]["arms"] for r in rows if "retry" in r):
            print(" ",h,x[h],x[h+"_wins"],x[h+"_losses"],x[h+"_v"],x[h+"_w"])


def report():
    t = get("school67")
    out = get("results67")
    history = get("history67")
    lessons(t)
    print("panel total parent exhausted mirror ordinary forward wide base balanced spread peak",
          "scarcity backward shuffled random_mean successors hard returns")
    table("seen",history["rows"],False)
    for name,rows in panels(out).items():
        table(name,rows,name in ("all","exchange"))
    headings = ("solves","ok","visits","labels","forward","reverse","joint","audit_labels",
                "verified_events","verified_contacts","exchanged","transport_events","transport_contacts")
    print("cost",*headings)
    for name,c in [("history",history["work"]),*out["costs"].items(),
                   ("tests",sum((Counter(v) for v in out["costs"].values()),Counter())),
                   ("training",sum((Counter(b[k]) for b in t["bank"].values()
                                    for k in ("cost","screen")),Counter()))]:
        print(name,*(c.get(k,0) for k in headings))


if __name__=="__main__":
    report()
