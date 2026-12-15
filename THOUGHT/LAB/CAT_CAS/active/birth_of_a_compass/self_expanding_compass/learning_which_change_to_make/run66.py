"""Rebuild decisions, assess interventions and seal all successes and failures.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter,defaultdict
from hashlib import sha256
import sys
from source66 import digest,require,parent,hashes,seal
from carrier66 import load,train
from cases66 import panels,scale,RESULT
from control66 import decide,stats,matrix,ARMS,MAX_EDITS
from geometry66 import sites,detect,propose
from search66 import extension,compile_engine
from audit66 import verify,audit
from run65 import frozen as older
from replay65 import alphabet

READER = "3a77367773f1fc08294e04a3594071bbc09fe935e5fe7a7cfe4dd6829e57513d"


def files():
    return dict(earlier=older(),result=RESULT,derived=sha256(extension()).hexdigest(),
                local=hashes("source66.py","school66.py","carrier66.py","geometry66.py",
                             "search66.py","audit66.py","control66.py","cases66.py",
                             "run66.py","protocol.md"))


def big(code,law):
    entries = []
    for d,name,W,D,pre in scale():
        costs = Counter()
        data,gains = sites(W,D),matrix(code)
        bad = detect(data,D,gains,law,costs)
        start = dict(costs)
        check = Counter(verify(W,D,law,code,bad))
        require(name!="masked" or bad,"missing adversarial pair")
        Q,edits,remaining = propose(data,D,gains,law,bad,costs,MAX_EDITS)
        if edits:
            check.update(verify(W,Q,law,code,remaining))
        m,n = 2*len(W),len(D)
        entries.append(dict(d=d,mode=name,m=m,n=n,public=digest([W,D]),construction=pre,
                            scan=start,total=costs,check=check,bad=bad,remaining=remaining,
                            edits=edits,all_pair_slots=m*(m-1)*n))
        print("index",d,name,m,len(bad),len(edits),len(remaining),start,flush=True)
    return entries


def run(mode):
    lock = files()
    code,rank,law,key = load()
    require(key==READER,"image")
    exe = compile_engine()
    lut,channel = alphabet()
    rows = []
    totals = defaultdict(lambda:defaultdict(Counter))
    for i,(group,W,D,k,prep,prior) in enumerate(panels()):
        row = decide(W,D,k,code,rank,law,exe,lut)
        replay = audit(row,W,D,law,code)
        if prior:
            require(row["plans"][row["first"]]["plan"]==prior,"changed old plan")
        for label in ARMS:
            c = stats(row,label)
            totals[group][label].update(c)
            require(c["events"]==c["localized"] and c["calls"]<=2 and c["ok"]>=c["old"],
                    "coverage or retention")
        row.update(i=i,group=group,prep=prep,audit=replay)
        rows.append(row)
        if i<3 or i%10==0:
            print(i,group,row["m"],row["decision"],len(row["bad"]),
                  " ".join(a for a in ARMS if stats(row,a)["ok"]),flush=True)
    for group,entries in totals.items():
        v = entries["self"]
        print(group,v["cases"],v["old"]," ".join(k+"="+str(v["ok"]) for k,v in entries.items()),
              flush=True)
    larger = big(code,law)
    require(lock==files(),"source drift")
    seal("results66",dict(reader=key,sources=lock,channel=channel,totals=totals,rows=rows,
                          larger=larger),mode)


if __name__=="__main__":
    mode = sys.argv[1]
    require(mode in ("record","check"),"mode")
    if mode=="check":
        train(mode)
    run(mode)
