"""Write and reopen a different physical setting before selecting any new contacts.

FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register
"""
from collections import Counter,defaultdict
from hashlib import sha256
import json
import subprocess
import sys

from source70 import HERE,inputs,require,seal,fetch
from rig70 import series
from register69 import Register
from tally69 import records
from induce69 import library
from score70 import grade


def isolated(phase,items):
    stream = "".join(json.dumps(x,separators=(",",":"))+"\n" for x in items)
    job = subprocess.run([sys.executable,"-IB",str(HERE/"reader70.py"),phase],
                         input=stream,text=True,stdout=subprocess.PIPE,check=True)
    answers = [json.loads(x) for x in job.stdout.splitlines()]
    require(len(items)==len(answers),"lost reader")
    return answers


def inherited(bank):
    image,rows = records()
    require(image["original"]==sha256(bank.origin).hexdigest(),"base weights")
    bank.store.update(image["stream"])
    _,tables,ids = library(bank.law["replies"])
    out,programs = [],[]
    for _,b,_ in rows:
        p = b["arms"]["student"]
        pages = b.get("pages")
        if not pages:
            # A correct bench prediction existed even if deployment failed.
            pages = bank.put(p["words"])
        u,v = bank.get(pages)
        law = bytes(tables[ids[u,v]])
        require(law.hex()==p["prediction"] and sha256(law).hexdigest()==b["law"],"inherited program")
        out.append(law)
        programs.append(pages)
    require(len(out)==48,"archive")
    return out,programs


def implement(tasks,bank,obs):
    records,requests,targets = [],[],[]
    for task,o in zip(tasks,obs,strict=True):
        tag = sha256(json.dumps(task,sort_keys=True).encode()).hexdigest()
        entry = dict(public=tag,obs=o)
        records.append(entry)
        if o["kind"]=="write":
            chunks = [(o["mask"]>>k)&127 for k in range(0,task["width"],7)]
            entry["pages"] = bank.put(chunks)
            opened = bank.get(entry["pages"])
            mask = sum(x<<(7*i) for i,x in enumerate(opened))
            require(opened==chunks and mask==o["mask"],"lost phase")
            requests.append(dict(task=task,mask=mask))
            targets.append(entry)
    for entry,p in zip(targets,isolated("deploy",requests),strict=True):
        entry["plan"] = p
    return records


def mismatch(tasks,rows):
    # Next independently derived setting on the same width and rig type.
    # Include only written settings in this rotation, not the outcome.
    groups = defaultdict(list)
    for i,(task,r) in enumerate(zip(tasks,rows,strict=True)):
        if "mask" in r["obs"]:
            groups[(i<96,task["width"])].append(i)
    cold = [0]*len(tasks)
    for ids in groups.values():
        for i,j in zip(ids,ids[1:]+ids[:1]):
            cold[i] = rows[j]["obs"]["mask"]
    return cold


def main(mode):
    lock = inputs()
    bank = Register()
    laws,programs = inherited(bank)
    print("48 inherited programs recovered",flush=True)
    tasks = list(series(laws))
    observations = isolated("observe",tasks)
    decisions = implement(tasks,bank,observations)
    weights = bank.finish()
    require(inputs()==lock,"source change")
    seal("weights70",dict(inputs=lock,programs=programs,**weights),mode)
    _,image = fetch("weights70")
    seal("decisions70",dict(weights=image,inputs=lock,rows=decisions),mode)
    frozen,key = fetch("decisions70")
    require(frozen["weights"]==image and frozen["rows"]==decisions,"decision drift")
    rows = frozen["rows"]
    rival = mismatch(tasks,rows)
    print("grading",len(rows),"locked decisions",flush=True)
    results = [grade(task,r,s) for task,r,s in zip(tasks,rows,rival,strict=True)]
    require(inputs()==lock,"source change")
    seal("results70",dict(decisions=key,weights=image,rows=results),mode)
    for a,b in ((0,96),(96,224),(224,len(rows))):
        print(a,b,Counter((r["old"]["ok"],r["oracle"]["possible"],r["student"]["ok"])
                          for r in results[a:b]))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"usage")
    main(sys.argv[1])
