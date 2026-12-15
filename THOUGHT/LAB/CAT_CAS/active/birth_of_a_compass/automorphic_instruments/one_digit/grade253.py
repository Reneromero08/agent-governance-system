"""Grade the separately sealed decisions and observations against even-sector intervals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
import json
from pathlib import Path

from cube253 import certify,lookup
from emit253 import PATTERNS,ARMS
from grade252 import LIMIT,score
from peel227 import lock,encoded,need,mode,save,digest
from predict253 import point
from sample242 import seeds
from transfer252 import U

REFS = ("cosine253_0.json","cosine253_1.json")
SOURCES = ("cosine253.py","cube253.py","predict253.py","emit253.py","PLAN253.md",
           "budgets253.json","forecasts253.json","grades252.json","grade252.py")+REFS


def load(name):
    return json.loads(lock(name))


def check(data):
    for k,h in data.items():
        need(digest(lock(k))==h,"Changed source "+k)


def references():
    refs = {}
    levels = seeds()
    old = [x for f in ("earlier_cosine252.json","later_cosine252.json") for x in load(f)["rows"]]
    for file in REFS:
        group = load(file)
        check(group["inputs"])
        check(group["seals"])
        need(group["modes"]==[[2,1],[4,3],[6,1],[11,8]],"New reference modes")
        for row in group["rows"]:
            i = row["id"]
            need(i not in refs and row["seed"]==levels[i]==old[i]["seed"],"Level identity")
            a,b = old[i]["gaps"][0]
            u,v = row["anchor"]
            need(max(a,u)<=min(b,v),"Independent anchors disagree")
            refs[i] = row["weights"]
    need(len(refs)==76,"Reference count")
    return [refs[i] for i in range(76)]


def panel(refs):
    predictions = load("forecasts253.json")
    check(predictions["inputs"])
    choices = load("budgets253.json")["rows"]
    tape = [list(map(int,row.split())) for row in lock("dense251.txt").splitlines()]
    need(len(tape)==len(refs)==76 and len(choices)==len(predictions["rows"])==380,"Panel")
    out = []
    for i,(x,ref) in enumerate(zip(tape,refs,strict=True)):
        clean = point(x)
        need(clean==predictions["rows"][5*i]["clean"],"Changed clean estimate")
        bound = certify(x,ref)
        patterns = {}
        for j,pattern in enumerate(PATTERNS):
            f = predictions["rows"][5*i+j]
            b = choices[5*i+j]
            need((f["i"],f["pattern"])==(i,pattern),"Wrong pilot")
            p = dict(pilot=score(b["pilot"],ref))
            for tag in ARMS:
                m = f["arms"][tag]
                n = b[tag]
                need(m["bits"]==n,"Receipt mismatch")
                observed = score(m["pair"],ref)
                verdict = lookup(bound,n)
                if verdict=="pass":
                    need(observed["state"]=="pass","Violation of certified tier")
                p[tag] = dict(depth=n,robust=verdict,point=observed,
                              readings=m["readings"],bits=m["extra"])
            patterns[pattern] = p
        consensus = predictions["rows"][5*i]["arms"]["primary"]["pair"]
        other = predictions["rows"][5*((i+1)%76)]["arms"]["primary"]["pair"]
        out.append(dict(id=i,reference=ref,clean=score(clean,ref),cost=bound,
                        reverse=score(consensus[::-1] if consensus else None,ref),
                        shifted=score(other,ref),pilots=patterns))
    return out


def summarize(rows):
    trials = {}
    for key in PATTERNS:
        group = [r["pilots"][key] for r in rows]
        info = {"pilot":Counter(x["pilot"]["state"] for x in group)}
        for tag in ARMS:
            trial = [x[tag] for x in group]
            exact = [x for x,r in zip(trial,rows,strict=True)
                     if x["depth"] is not None and r["cost"]["lower"]==r["cost"]["upper"]==x["depth"]]
            above = [r["id"] for x,r in zip(trial,rows,strict=True)
                     if x["depth"] is not None and r["cost"]["upper"] is not None
                     and x["depth"]>r["cost"]["upper"]]
            below = [r["id"] for x,r in zip(trial,rows,strict=True) if x["robust"]=="miss"]
            info[tag] = dict(depths=Counter(str(x["depth"]) for x in trial),
                             total=sum(x["bits"] for x in trial),
                             readings=sum(x["readings"] for x in trial),
                             robust=Counter(x["robust"] for x in trial),
                             actual=Counter(x["point"]["state"] for x in trial),
                             exact=len(exact),over=above,under=below)
        trials[key] = info
    base = [r["cost"] for r in rows]
    fixed = {b:Counter(lookup(v,b) for v in base) for b in range(12)}
    return dict(clean=Counter(r["clean"]["state"] for r in rows),
                largest_clean=max(r["clean"]["worst"] for r in rows),
                reserve_breaks=[r["id"] for r in rows if r["clean"]["worst"]>12*U//1000],
                reverse=Counter(r["reverse"]["state"] for r in rows),
                shifted=Counter(r["shifted"]["state"] for r in rows),
                fixed=fixed,minimum=sum(v["lower"] for v in base),
                sufficient=sum(v["upper"] for v in base) if all(v["upper"] is not None for v in base) else None,
                unresolved=[r["id"] for r in rows if r["cost"]["lower"]!=r["cost"]["upper"]],
                trials=trials)


def run(write):
    rows = panel(references())
    summary = summarize(rows)
    for k,v in summary.items():
        if k!="trials":
            print(k,v)
    for k in PATTERNS:
        for arm in ARMS:
            t = summary["trials"][k][arm]
            print(k,arm,t["robust"],t["actual"],t["under"],t["exact"])
    src = {n:digest(lock(n)) for n in SOURCES}
    src["grade253.py"] = digest(Path(__file__).read_bytes())
    save("grades253.json",encoded(dict(inputs=src,rows=rows,summary=summary,
         earlier=summarize(rows[:43]),later=summarize(rows[43:]))),write)


if __name__=="__main__":
    run(mode())
