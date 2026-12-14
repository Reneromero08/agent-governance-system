"""Grade the original, parity and split encoders and check all cosine boxes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh binding239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from collections import Counter
from flint import ctx

from bound235 import load,pins
from read235 import UNIT
from read239 import parity,cases,RUNS
from panel234 import perm
from colour238 import CODE,P
from wave239 import args,triples,seeds
from peel227 import need,encoded,save

FILES = ("binding239.py","read239.py","wave239.py","cosine239.py","bound235.json",
         "bound236.json","panel234.py","colour238.py","read235.py","read236.py")


def xmap(i,u):
    # If i sends sorted x to sorted y, and u sends sorted y to sorted z,
    # then the x recorder sees u after i. It never needs y.
    return P.index(tuple(P[u][t] for t in P[i]))


def messages(i,word):
    u,v = word
    a = xmap(i,u)
    return dict(frozen=CODE[u],pair=(u,v),one=parity(i),
                split=(parity(a),u),x_only=(a,xmap(i,v)),joint=i)


def alternatives(row):
    d = {i:list(map(tuple,words)) for i,words in row["links"]}
    need(len(d)==len(row["links"]) and tuple(row["sent"]) in d[row["target"]],"Link identity")
    return d


def grade(row):
    d = alternatives(row)
    truth = messages(row["target"],row["sent"])
    support = {k:{} for k in truth}
    for i,words in d.items():
        for word in words:
            for k,y in messages(i,word).items():
                support[k].setdefault(y,set()).add(i)
    results = {}
    for k,t in truth.items():
        need(row["target"] in support[k][t],"Wrong release")
        results[k] = (int(all(len(g)==1 for g in support[k].values())),
                      int(len(support[k][t])==1))
    return results


def tally(rows):
    records = [grade(r) for r in rows]
    stats = {}
    for k in records[0]:
        stats[k] = dict(guaranteed=sum(r[k][0] for r in records),
                        realized=sum(r[k][1] for r in records),
                        failures=[i for i,r in enumerate(records) if not r[k][0]])
    return dict(n=len(rows),sizes=dict(Counter(len(r["links"]) for r in rows)),
                oriented=sum(bool(r["direction"]) for r in rows),
                common=sum(r.get("shared",False) for r in rows),scores=stats)


def reference(group):
    source = load(group+"_cosine239.json")
    need([v["seed"] for v in source["rows"]]==seeds(group),"Centers")
    refs = []
    for row in source["rows"]:
        b = row["gaps"]
        refs.extend([b,[[-h,-l] for l,h in b]])
    return refs


def check(group):
    lifts = load(group+"_wave239.json")["lifts"]
    refs = reference(group)
    least = {"axis":None,"mixed":None}
    def margin(k,n):
        need(n>=0,"Reference outside "+k+" allowance")
        if least[k] is None or n<least[k]:
            least[k] = n
    for t,(rows,tag,seed,ds) in zip(triples(),cases(group,lifts),strict=True):
        def at(col):
            return [refs[t[j]] for j in perm(seed,tag+"."+col,3)]
        for _,flip,(a,x,y),paid in rows:
            s = -1 if flip else 1
            for boxes,c,col,f in (([u[0] for u in a],0,"a",1),([u[1] for u in a],1,"a",1),
                                  (x,0,"x",s),(y,1,"y",s)):
                for (l,h),b in zip(boxes,at(col),strict=True):
                    margin("axis",min(min(f*v-l,h-f*v) for v in b[c]))
            for j,z in paid:
                d = ds[j]
                for center,(u,v) in zip(z,at("z"+str(j)),strict=True):
                    worst = max(abs(center*UNIT-s*(i*d["c"]+k*UNIT)) for i in u for k in v)
                    margin("mixed",d["cap"]*UNIT-worst)
    return least


def rectangle(r):
    # Diagonal pilot ranks give an explicit rectangle for independent encoders.
    cells = set()
    for i,words in alternatives(r).items():
        for u,v in words:
            if u==v:
                cells.add((xmap(i,u),u,i))
    full = [x for x in range(6) if len({y for a,y,i in cells if a==x})==6]
    return sorted(p for p in cells if p[0] in full) if len(full)>=2 else []


def run(group,write):
    ctx.threads,ctx.prec = 1,192
    keys = tuple(group+"_"+s+"239.json" for s in ("wave","cosine","read"))
    data = load(keys[-1])["cases"]
    stats = {k:tally(data[k]) for k in RUNS}
    witness = [[i,rectangle(r)] for i,r in enumerate(data["nominal"]) if rectangle(r)]
    for k,s in stats.items():
        print(group,k,s["sizes"],s["oriented"],s["common"],
              {a:(d["guaranteed"],d["realized"]) for a,d in s["scores"].items()},flush=True)
    least = check(group)
    print("Least slack",least,"rectangles",[i for i,v in witness])
    save(group+"_binding239.json",encoded(dict(inputs=pins(*FILES,*keys),stats=stats,
                                                slack=least,rectangles=witness)),write)


if __name__=="__main__":
    a = args()
    run(a.group,a.write)
