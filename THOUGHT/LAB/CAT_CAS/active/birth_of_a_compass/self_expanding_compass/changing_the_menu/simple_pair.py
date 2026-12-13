"""Post hoc fixed construction from two clean binary sensors in the public catalogue.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the experiment and the interpretation of a port response from archived evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
from itertools import combinations,product
import json

from menu_shapes import check,digest,ident,inputs,tests
from memory_menu import ROOT,cli,save
from menu_operations import prepare,primitives,purchase,value
from port_reader import OUTCOMES,actions,future,inspect,reply_index,retained
from measure_width import performance
from ceiling import analyze

PIN = "7217d0756128b242617410075463a048a7eb3f25389c502930bde0bda2dc5209"


def shortcut(w):
    # Test all raw pairs for a two-bit code on each public context.
    # Once found, make one branch of the second bit inaccessible
    # to each of the last two questions. No historical shape lookup.
    raw = inputs(w).tolist()
    for n,(a,b) in enumerate(combinations(range(len(raw)),2),1):
        values = {}
        for (g,y),x,z in zip(w.roles,raw[a],raw[b],strict=True):
            if values.setdefault((g,x,z),y)!=y:
                break
        else:
            def find(k):
                for j,f in enumerate(primitives()):
                    diff = {value(f,x,y)^int(x==k and y==1) for x,y in product((0,1),repeat=2)}
                    if len(diff)==1:
                        return j
                raise ValueError("No branch switch")
            return dict(kind="mask",action=[[0,a,a],[find(0),a,b],[find(1),a,b]],anchor=0,pairs=n)
    return dict(kind="defer",anchor=None,pairs=n)


def run(write):
    # The registered results were already visible when this control
    # was designed. They are used for scoring the follow-ups only.
    bound = []
    for level,seed,n,w in tests():
        p = shortcut(w)
        z,_ = prepare(w,p)
        ob = inspect(z) if z is not None else None
        family = [retained(ob,p["anchor"],r) for r in OUTCOMES]
        tasks = future(seed,n)
        branch = actions(tasks,dict(simple=family))["choices"]["simple"]
        bound.append(dict(seed=seed,source=ident(vars(w)),pick=p,choices=branch,
                          tasks=[ident(vars(t)) for t in tasks]))
    commitment = ident(bound)
    raw = (ROOT/"scores.json").read_bytes()
    check(digest(raw)==PIN,"Different transfer set")
    groups = json.loads(raw)["groups"]
    totals = [Counter() for _ in groups]
    for (level,seed,n,w),b in zip(tests(),bound,strict=True):
        row = groups[level][seed%10000]
        check(row["seed"]==seed==b["seed"] and [t["world"] for t in row["future"]]==b["tasks"],
              "Unlinked results")
        p = b["pick"]
        r = purchase(w,p,PIN)
        reply = None
        if p["kind"]!="defer":
            reply = r["outcome"]["won"]
            check(reply==analyze(prepare(w,p)[0])([0,1,2])[1],"Independent planner mismatch")
        both = (reply,reply[::-1]) if reply is not None else (None,None)
        decisions = [b["choices"][reply_index(q)] for q in both]
        score = performance(decisions,[t["won"] for t in row["future"]])
        b.update(result=score,trial=r)
        totals[level].update({k:v for k,v in score.items() if type(v)==int})
        totals[level].update(pairs=p["pairs"],inputs=r.get("compiled",{}).get("inputs",0))
    print("Post hoc",totals,flush=True)
    save("simple.json",dict(parent=PIN,commitment=commitment,rows=bound,totals=totals),write)


if __name__=="__main__":
    run(*cli(0))
