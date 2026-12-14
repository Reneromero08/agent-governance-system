"""Compare the live Compass reader with frozen probe-7 records, after acquisition.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay_window.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 safe acquisition and collision detection for a limited observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration of the Compass on measured Picard data
OFF-FRAME: screen possible parity conflicts on probe 7 under declared scalar bounds
"""
from collections import Counter
from itertools import chain
from math import comb
from bound235 import load,pins
from compass_window import COST,from_rows,scan
from binding239 import xmap
from read236 import P
from select240 import alphabet
from peel227 import save,need,encoded,mode

SRC = ("replay_window.py","compass_window.py","feedback241.py","select240.py","binding239.py",
       "peel227.py","predict238.py","colour238.py","read239.py","common236.py","review238.py",
       "witness236.py","read235.py","read236.py","bound235.py","bound235.json","bound236.json",
       "low_wave239.json","high_wave239.json","extend240.json","gas240.json","first241.json",
       "sample242.json","gas242.json","select240.json","screen241.json","screen242.json")


def blocks():
    base = load("low_wave239.json")["lifts"]+load("high_wave239.json")["lifts"]
    old = [x[:16]+z[:2] for x,z in zip(base,load("extend240.json")["extra"],strict=True)]
    a = [x[:16]+x[20:22] for x in load("gas240.json")["lifts"]]
    b = load("first241.json")["lifts"]
    c = load("gas242.json")["lifts"]
    need(list(map(len,(old,a,b,c)))==[32,32,22,66],"Panel drift")
    return old,a,b,c


def rank(t,n,s):
    # Count prior first and second choices in lexicographic order.
    i,j,k = t
    need(0<=i<j<k<n and (not s or i<s<=k),"Invalid triple")
    ahead = comb(n,3)-comb(n-i,3)
    if s:
        ahead -= comb(s,3)-comb(s-i,3)
    before = comb(n-i-1,2)-comb(n-j,2)
    if s:
        before -= comb(s-i-1,2)-comb(max(0,s-j),2)
    return ahead+before+k-max(s,j+1)


def acquire(rows,split,stress,samples=None):
    calls = {kind:set() for kind in COST}
    stages = {"window":[],"full":[]}
    access = from_rows(rows)
    def read(i,kind):
        need(i not in calls[kind],"Repeated charge")
        calls[kind].add(i)
        return access(i,kind)
    result = scan(len(rows),read,split=split,stress=stress,samples=samples,
                  trace=lambda step,t:stages[step].append(t))
    need(result["read_rows"]=={k:len(s) for k,s in calls.items()},"Call accounting")
    need(calls["x"]==set(range(len(rows))) and
         calls["packet"]==set(chain.from_iterable(stages["window"])) and
         calls["paired"]==set(chain.from_iterable(stages["full"])),"Nonlocal access")
    for step,ts in stages.items():
        need(len(ts)==len(set(ts))==result[step],"Repeated candidate")
    data = {k:v for k,v in result.items() if k!="warnings"}
    data["steps"] = {key:[rank(t,len(rows),split) for t in ts] for key,ts in stages.items()}
    data["actions"] = {rank(d["triple"],len(rows),split):d for d in result["warnings"]}
    need(len(data["actions"])==result["alarms"],"Duplicate action")
    return data,calls


def expected(study,name):
    if study==240:
        key = "stress" if name=="new_stress" else name
        a = load("select240.json")["groups"][key]
        return a["n"],{d["index"]:d for d in a["flags"]},[],None
    r = load(f"screen{study}.json")["results"][name]
    return r["n"],{int(k):d for k,d in r["details"].items()},r["actual"],r.get("selected")


def validate(out,study,name):
    n,events,actual,selected = expected(study,name)
    need(n==out["triples"] and set(out["actions"])==set(events),"Changed warnings")
    if selected is not None:
        need(sorted(out["steps"]["window"])==selected,"Changed diameter gate")
    asked = {}
    for i,record in events.items():
        action = out["actions"][i]
        need(tuple(record["triple"])==action["triple"],"Changed row labels")
        # 242 saved every link, while 240 and 241 have explicit message bins.
        if study==242:
            bins = {}
            for target,words in record["report"]["links"]:
                for (u,) in words:
                    q = [P[u][j] for j in P[target]]
                    bit = (int(q[0]>q[1])+int(q[0]>q[2])+int(q[1]>q[2]))%2
                    bins.setdefault((bit,u),set()).add(target)
            classes = {m:ps for m,ps in bins.items() if len(ps)>1}
        else:
            classes = {tuple(m):set(p) for m,p in record.get("ties",record.get("before",[])) if len(p)>1}
        predicted = {r["message"]:{p for p,_ in r["targets"]} for r in action["requests"]}
        need(classes==predicted,"Wrong message support")
        for req in action["requests"]:
            bit,u = req["message"]
            answers = dict(req["targets"])
            need(len(set(answers.values()))==len(answers),"Conflicting repair")
            for p,digit in answers.items():
                pos = P[xmap(p,u)][0]
                need(digit==(int(pos==0) if req["size"]==2 else pos) and
                     0<=digit<req["size"] and alphabet(p,u)==(bit,u),"Rank anchor")
        if "report" in record:
            truth = record["report"]
            p,u = truth["p"],truth["sent"][0]
            for req in action["requests"]:
                if req["message"]==alphabet(p,u):
                    need(p in dict(req["targets"]),"Missing true link")
                    asked[i] = req["size"]
    need(sorted(asked)==actual,"Actual message drift")
    out["actual_questions"] = dict(Counter(asked.values()))


def run(write):
    old,*panels = blocks()
    v = load("sample242.json")
    h = v["heights"].index(14)
    samples = [[s*x for x in q["values"]["amp"][h]] for q in v["rows"] for s in (1,-1)]
    results,usage = {},{}
    for k,new in enumerate(panels,240):
        for stress in (False,True):
            contact = {key:set() for key in COST}
            for g in ("new","mixed"):
                if k==240 and stress and g=="mixed":
                    continue  # no recorded stress comparison here
                name = g+("_stress" if stress else "")
                rows,s = (old+new,len(old)) if g=="mixed" else (new,0)
                out,calls = acquire(rows,s,stress)
                if k==242:
                    wave = samples if s else samples[-len(new):]
                    scheduled,again = acquire(rows,s,stress,wave)
                    need(calls==again and out["actions"]==scheduled["actions"],"Priority changed answers")
                    out["wave_order"] = scheduled["steps"]["full"]
                    out["wave_last_alert"] = max((out["wave_order"].index(i)+1 for i in
                                                  out["actions"]),default=0)
                    for key in COST:
                        contact[key].update(j+(0 if s else len(old)) for j in calls[key])
                validate(out,k,name)
                results[f"{k}_{name}"] = out
                print(k,name,out["triples"],out["window"],out["full"],out["alarms"],
                      out["actual_questions"],out["scalars"],out["available"],out.get("wave_last_alert"))
            if k==242:
                total = sum(COST[key]*len(ids) for key,ids in contact.items())
                usage["stress" if stress else "nominal"] = dict(
                    accessed={key:sorted(ids) for key,ids in contact.items()},
                    scalars=total,available=18*(len(old)+len(new)))
                print("Both panels with shared cache",total,{k:len(v) for k,v in contact.items()})
        old = old+new
    save("window242.json",encoded(dict(inputs=pins(*SRC),panels=results,usage=usage)),write)


if __name__=="__main__":
    run(mode())
