"""Lock the discoveries before transfer, then seal the plans before grading.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from collections import Counter
from hashlib import sha256
import json
import subprocess
import sys

from source71 import require,HERE,KEYS,prior,seal,fetch,sources
from register69 import Register
from induce69 import library
from rig70 import archive,fresh,WIDTHS,COUNT
from tally69 import records
from sweep71 import school,SCHOOLS,rig,devices,panels,REPEATS,bench
from replay71 import verify_program,verify


def isolated(script,packets,stage=None):
    cmd = [sys.executable,"-IB",str(HERE/(script+".py"))]
    if stage:
        cmd.append(stage)
    data = "".join(json.dumps(v,separators=(",",":"))+"\n" for v in packets)
    p = subprocess.run(cmd,input=data,text=True,check=True,stdout=subprocess.PIPE)
    results = [json.loads(s) for s in p.stdout.splitlines()]
    require(len(results)==len(packets),"lost answers")
    return results


def encode(word):
    # A leading delimiter, then two bits for each anonymous instruction.
    n = 1
    for j in word:
        n = n*4+j
    return [(n>>k)&127 for k in range(0,n.bit_length(),7)]


def decode(block,gates):
    n = sum(v<<(7*j) for j,v in enumerate(block))
    ops = []
    while n>1:
        n,j = divmod(n,4)
        ops.append(j)
    require(n==1,"delimiter")
    out = list(range(len(gates[0])))
    for j in reversed(ops):
        out = [gates[j][v] for v in out]
    return ops[::-1],out


def study(bank):
    rigs = [school(i) for i in range(SCHOOLS)]
    nofold = [dict(t,gates=[g for g in t["gates"] if len(set(g))==t["q"]]) for t in rigs]
    lessons = isolated("discover71",rigs,"compose")
    reversible = isolated("discover71",nofold,"compose")
    for t,o,z in zip(rigs,lessons,reversible,strict=True):
        o["reversible"] = z
        o["recovered"] = {}
        o["pages"] = {}
        for name,word in o.get("words",{}).items():
            page = bank.put(encode(word))
            ops,f = decode(bank.get(page),t["gates"])
            require(word==ops,"instruction drift")
            o["pages"][name] = page
            o["recovered"][name] = f
    return lessons


def prior_tasks(bank):
    weights,key = prior.fetch("weights70")
    require(key==KEYS["weights70"] and sha256(bank.origin).hexdigest()==weights["original"],"register")
    bank.store.update(weights["stream"])
    _,tables,ids = library(bank.law["replies"])
    _,logs = records()
    laws = []
    for pages,(_,b,_) in zip(weights["programs"],logs,strict=True):
        u,v = bank.get(pages)
        law = bytes(tables[ids[u,v]])
        require(sha256(law).hexdigest()==b["law"],"law")
        laws.append(law)
    panels70 = list(archive(laws))+[fresh(d,i) for d in WIDTHS for i in range(COUNT)]
    return [dict(q=4,x=p["x"],t=p["t"]) for p in panels70]


def prepare(archive70,lessons,chosen):
    requests = []
    for i,task in enumerate(archive70):
        # The schedule has no access to which arms previously failed.
        entry = lessons[i%SCHOOLS]
        arms = {k:entry["recovered"].get(k) for k in ("short","rich","stable")}
        requests.append(dict(archive=True,panel=task,arms=arms,grid=bench(4,0,1)["grid"]))
    for (q,a,b),program in zip(devices(),chosen,strict=True):
        arms = {k:program[k].get("table") for k in ("transfer","erased")}
        for name,p in zip(("positive","negative"),program["both"]):
            arms[name] = p["table"]
        for i in range(REPEATS):
            requests.append(dict(panel=panels(q,i),arms=arms,grid=rig(q,a,b)["grid"]))
    return requests


def grade(requests,plans,choices):
    old,tag = prior.fetch("decisions70")
    require(tag==KEYS["decisions70"],"prior decisions")
    out = []
    for spec,program in zip(devices(),choices,strict=True):
        verify_program(spec,program,rig(*spec)["mix"])
    # Controls with named exponents run only after the reader is sealed.
    controls = [dict(p,arms={str(k):[(k*x)%p["panel"]["q"] for x in range(p["panel"]["q"])]
                             for k in (0,1,2,-2)}) for p in requests[224:]]
    baselines = isolated("deploy71",controls)
    for i,(r,choice) in enumerate(zip(requests,plans,strict=True)):
        if i<224:
            spec = (4,0,1)
            before = old["rows"][i]["obs"]["old"]
            if before["ok"]:
                require(all(v==before for v in choice.values()),"lost parent")
        else:
            spec = devices()[(i-224)//REPEATS]
        row = verify(r["panel"],spec,r["arms"],choice)
        if i>=224:
            c = controls[i-224]
            row.update(verify(c["panel"],spec,c["arms"],baselines[i-224]))
        out.append(row)
    return dict(rows=out,control_plans=baselines)


def run(mode):
    lock = sources()
    bank = Register()
    history = prior_tasks(bank)
    lessons = study(bank)
    stage = bank.finish()
    require(sources()==lock,"source drift")
    seal("school71",dict(inputs=lock,lessons=lessons,weights=stage),mode)
    study_lock,k = fetch("school71")
    require(study_lock["lessons"]==lessons,"seat")
    # Only the first school's reopened mapping crosses to a different
    # alphabet. No examples of successful transfers enter the search.
    live = study_lock["lessons"][0]["recovered"].get("stable",[])
    require(bool(live),"no transferable program")
    benches = [dict(bench=rig(*spec),memory=live) for spec in devices()]
    choice = isolated("discover71",benches,"choose")
    seal("responses71",dict(parent=k,choices=choice),mode)
    chosen,j = fetch("responses71")
    require(chosen["choices"]==choice,"rig response drift")
    requests = prepare(history,lessons,chosen["choices"])
    plans = isolated("deploy71",requests)
    require(sources()==lock,"source drift")
    seal("plans71",dict(parent=j,plans=plans),mode)
    locked,h = fetch("plans71")
    require(plans==locked["plans"],"wiring drift")
    results = grade(requests,locked["plans"],choice)
    require(sources()==lock,"source drift")
    seal("results71",dict(parent=h,**results),mode)
    for lo,hi in ((0,224),(224,len(plans))):
        print(lo,hi,Counter(n for row in results["rows"][lo:hi] for n,v in row.items() if v["ok"]))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"usage")
    run(sys.argv[1])
