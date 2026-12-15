"""Standalone accounting on the three sealed packets. No learner import.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
FIXED = ("uniform","minimax","focus","local","direct","weak","mixed","sharp","guard")


def get(stem):
    raw = (HERE/(stem+".holo")).read_bytes()
    tag = sha256(raw).hexdigest()
    if tag!=(HERE/(stem+".sha256")).read_text().strip():
        raise ValueError("receipt")
    return json.loads(raw)["geometry"]["coordinates"],tag


def records():
    image,k = get("weights69")
    log,j = get("chains69")
    data,_ = get("results69")
    assert log["weights"]==data["reader"]==k and data["decisions"]==j
    assert image["inputs"]==log["inputs"]
    return image,list(zip(log["first"],log["second"],data["rows"],strict=True))


def price(t):
    return len(t.get("trial",{}).get("trace",[]))


def loss(b,r,name):
    return price(b["arms"][name]) if r["arms"][name]["ok"] else 13


def report(rows):
    n = len(rows)
    print("chains",n,"first",sum(r["first"]["ok"] for a,b,r in rows),
          "first queries",sum(price(a["response"]) for a,b,r in rows))
    for name in ("a","b","c"):
        print(name,"initial",Counter((r[name]["clean"]["ok"],r[name]["required"]["ok"])
                                     for _,_,r in rows))
    print("arm solved paid capped at6 faster_than_student slower tie predictions filter wire_tests")
    for name in sorted(set.intersection(*(set(r["arms"]) for a,b,r in rows))):
        costs = Counter()
        for _,b,r in rows:
            z = b["arms"][name]
            w = z.get("trial",{}).get("work",{})
            q = price(z)
            assert q<=12
            v = loss(b,r,name)
            base = loss(b,r,"student")
            costs.update(ok=r["arms"][name]["ok"],paid=q,capped=v,early=int(v<=6),
                         faster=int(v<base),slower=int(v>base),equal=int(v==base),
                         pred=w.get("predictions",0),filter=w.get("filter",0),
                         tests=z.get("plan",{}).get("cost",{}).get("tests",0))
        print(name,*costs.values())
    for key in ("fixed","transfer","adequate","retain"):
        print(key,sum(r.get(key,{}).get("ok",0) for _,_,r in rows))
    print("repeat",Counter(r["arms"].get("repeat",{}).get("status") for _,_,r in rows))
    print("unseen",Counter((r["stress"]["in_plan"],r["stress"]["status"]) for _,_,r in rows))
    print("lesson",Counter(b["arms"]["student"].get("mode") for a,b,r in rows))
    for key in ("first","student","transfer"):
        zs = [r["arms"]["student"] if key=="student" else r.get(key,{}) for _,_,r in rows]
        print(key,{k:sum(x.get(k,0) for x in zs) for k in ("events","contacts","rotated")},
              Counter(x.get("width") for x in zs))
    for name in ("student","erased","minimax","switched"):
        print(name,"cumulative", [sum(loss(b,r,name)<=k for _,b,r in rows) for k in range(1,13)])


if __name__=="__main__":
    image,rows = records()
    print("pages",len(image["stream"]),image["charges"])
    print("lesson",sum((Counter(a["response"].get("lesson",{}).get("work",{}))
                        for a,_,_ in rows),Counter()))
    for domain in ("ports","groups","all"):
        print(domain)
        report([x for x in rows if domain in ("all",x[2]["family"])])
