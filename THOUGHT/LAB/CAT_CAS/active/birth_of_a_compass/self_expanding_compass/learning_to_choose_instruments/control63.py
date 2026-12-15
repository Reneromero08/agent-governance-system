"""Teach a policy on the consequences of its own simulated questions, then commit blind choices.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
from collections import Counter
import hashlib
import json
from random import Random
import subprocess
import sys
from source63 import require,HERE,seal,fetch,hashes
from carrier63 import load
from families63 import problems,sources
from chooser63 import observe,pick
from instrument63 import index,BINARY

READER = "1c156579c6bdfc52336dab446b92a0fa647b4eb91d55d5ff607db2b8dc53b9da"
POLICIES = ("adaptive","initial","count","old","shuffled")
ACTIONS = {-1:"sign",0:"plain",1:"bias",17:"weight",18:"learn",35:"signed"}


def dependencies():
    return hashes("source63.py","school63.py","instrument63.py","chooser63.py","control63.py")


def files():
    return dict(policy=dependencies(),case=sources(),
                test=hashes("families63.py","audit63.py","run63.py","protocol.md"))


def teach(mode):
    s = subprocess.run([sys.executable,"-IB",str(HERE/"chooser63.py")],input=b"[]",capture_output=True)
    require(s.returncode==0,s.stderr[:500])
    report = json.loads(s.stdout)
    require(report["law"]==fetch("school63")[0]["study"]["code"]==18,"selected law")
    print("policies",[(name,report[name]["tree"]) for name in POLICIES[:4]],flush=True)
    seal("policy63",dict(policy=report,inputs=dependencies(),reader=READER),mode)


def digest(v):
    return hashlib.sha256(json.dumps(v,separators=(",",":"),sort_keys=True).encode()).hexdigest()


def choices(mode):
    words,key = load()
    school,policy_key = fetch("policy63")
    policy = school["policy"]
    require(school["inputs"]==dependencies() and key==school["reader"]==READER
            and policy["law"]==words[3],"choice lineage")
    receipts = []
    for j,case in enumerate(problems()):
        name,n,W,deck,d,bill,info = case
        c = Counter()
        x = observe(W,n,deck,words[3],c)
        selection = {p:pick(policy[p]["tree"],x) for p in POLICIES}
        # Reorder sites, world presentation and questions together.
        r = Random(63393000+j)
        perm = r.sample(range(n),n)
        V = [sum(((w>>i)&1)<<v for i,v in enumerate(perm)) for w in reversed(W)]
        alt = [tuple(perm[k] for k in q) for q in reversed(deck)]
        require(x==observe(V,n,alt,words[3],Counter()),"index leak")
        receipts.append([name,digest(case),bill,x,c,selection])
    seal("choices63",dict(policy=policy_key,files=files(),records=receipts),mode)


def acquire(mode):
    words,key = load()
    selected,source = fetch("choices63")
    require(selected["files"]==files() and key==READER,"policy drift")
    results = []
    for j,(case,receipt) in enumerate(zip(problems(),selected["records"],strict=True)):
        name,n,W,deck,d,bill,info = case
        require(digest(case)==receipt[1],"case mismatch")
        plans = {}
        for a,b in ACTIONS.items():
            p = words[3] if b=="learn" else a
            limit = 2*d-3 if p==BINARY else d
            tree,cost = index(W,deck,p,limit,3)
            plans[b] = [p,limit,cost,tree]
        for label,backtrack in (("greedy",1),("reorder",3)):
            fresh = list(deck)
            if label=="reorder":
                Random(63194200+j).shuffle(fresh)
            tree,cost = index(list(reversed(W)),fresh,words[3],d,backtrack)
            plans[label] = [words[3],d,cost,tree]
        results.append(plans)
        if j%80==79:
            print("planned",j+1,flush=True)
    seal("trees63",dict(choices=source,reader=key,records=results),mode)


if __name__=="__main__":
    teach(sys.argv[1])
