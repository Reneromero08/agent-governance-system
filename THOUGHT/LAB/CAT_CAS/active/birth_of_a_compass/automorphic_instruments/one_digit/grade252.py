"""Score ordered predictions against outward independent even companion intervals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
import json

from grade251 import BOXES, LIMIT, U
from peel227 import digest, encoded, lock, mode, need, save
from sample242 import seeds

NEW = ("earlier_cosine252.json","later_cosine252.json")
PRIMES = ("13","17","29")
ARMS = ("primary","alternate","uncorrected","swapped","shifted","plus","minus",
        "primary_noise","alternate_noise")


def pair(s,y):
    a,b = s
    c,d = y
    return [[a+c//2,b+(d+1)//2],[a+(-d)//2,b+(-c+1)//2]]


def references():
    old,new = [],[]
    for file in BOXES+NEW:
        v = json.loads(lock(file))
        if file in NEW:
            for name,h in v["inputs"].items():
                need(h==digest(lock(name)),"Changed cosine input")
            need(v["targets"]==[[2,1],[4,3],[4,1],[7,6],[5,2],[9,8]],"New modes")
            new.extend(v["rows"])
        else:
            need(v.get("target",v.get("targets"))==[[1,1],[2,1],[4,3],[3,2],[7,4]],
                 "Comparator modes")
            old.extend(v["rows"])
    refs = []
    for seed,a,b in zip(seeds(),old,new,strict=True):
        need(a["seed"]==b["seed"]==seed,"Identity")
        for (l,h),(u,v) in zip(a["coefficients"][1:3]+a["gaps"][:1],
                               b["coefficients"][:2]+b["gaps"][:1],strict=True):
            need(max(l,u)<=min(h,v),"Even anchors disagree")
        refs.append({"13":pair(a["coefficients"][3],a["gaps"][1]),
                     "17":pair(b["coefficients"][2],b["gaps"][1]),
                     "29":pair(b["coefficients"][4],b["gaps"][2])})
    need(len(refs)==76,"Missing references")
    return refs


def score(pred,ref,noise=False):
    if pred is None:
        return dict(state="abstain")
    if not noise:
        pred = [[z,z] for z in pred]
    # Noise enclosures are outer bounds. A large radius is not a witness.
    far,near = [],[]
    for (x,y),(a,b) in zip(pred,ref,strict=True):
        need(x<=y and a<=b,"Reversed interval")
        far.append(max(abs(x-b),abs(y-a)))
        near.append(max(0,a-y,x-b))
    state = "pass" if max(far)<=LIMIT else ("miss" if max(near)>LIMIT else "open")
    return dict(state=state,worst=max(far),best=max(near))


def evaluate(forecasts,refs):
    out = []
    for j,(r,ref) in enumerate(zip(forecasts,refs,strict=True)):
        row = {}
        for p in PRIMES:
            data = r["terms"][p]
            x = data["primary"]["pair"]
            alt = forecasts[(j+1)%len(forecasts)]["terms"][p]["primary"]["pair"]
            grades = {tag:score(v["pair"],ref[p]) for tag,v in data.items()}
            grades["swapped"] = score(x[::-1] if x else None,ref[p])
            grades["shifted"] = score(alt,ref[p])
            for tag in ("primary","alternate"):
                grades[tag+"_noise"] = score(data[tag]["box"],ref[p],True)
            for tag in ("primary","plus","minus"):
                a = data[tag]["pair"]
                if a is not None and data["primary"]["box"] is not None:
                    need(all(l<=v<=h for (l,h),v in zip(data["primary"]["box"],a,strict=True)),
                         "Escaped noise enclosure")
            row[p] = dict(reference=ref[p],grades=grades)
        out.append(row)
    return out


def summary(rows):
    table = {}
    for p in PRIMES:
        table[p] = {}
        for arm in ARMS:
            scores = [r[p]["grades"][arm] for r in rows]
            counts = Counter(t["state"] for t in scores)
            early = Counter(t["state"] for t in scores[:43])
            late = Counter(t["state"] for t in scores[43:])
            worst,i = max((v.get("worst",-1),i) for i,v in enumerate(scores))
            table[p][arm] = dict(counts=counts,earlier=early,later=late,worst=worst,
                                 level=i,failures=[j for j,v in enumerate(scores)
                                                   if v["state"]!="pass"])
    return table


def replay():
    f = json.loads(lock("sealed252.json"))
    need(f["scale"]==U and all(digest(lock(n))==h for n,h in f["inputs"].items()),
         "Changed forecast inputs")
    return evaluate(f["rows"],references())


def run(write):
    rows = replay()
    table = summary(rows)
    for p in PRIMES:
        for arm in ARMS:
            v = table[p][arm]
            print(p,arm,dict(v["counts"]),v["worst"]/U,v["level"])
    source = {n:digest(lock(n)) for n in ("sealed252.json","grade251.py")+BOXES+NEW}
    from pathlib import Path
    source["grade252.py"] = digest(Path(__file__).read_bytes())
    save("grades252.json",encoded(dict(inputs=source,limit=LIMIT,summary=table,rows=rows)),write)


if __name__=="__main__":
    run(mode())
