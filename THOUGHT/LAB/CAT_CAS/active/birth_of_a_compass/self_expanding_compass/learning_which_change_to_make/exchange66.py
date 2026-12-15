"""Exploratory exchange of two paid contacts. Evaluate covariance on complete policies.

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
from collections import Counter
import sys
import numpy as np
from source66 import require,digest,fetch,seal,hashes
from origin66 import trial,load,alphabet,prepare,compile_engine,cohort,replay,PRIOR
from search66 import boost
from control66 import SCALE

KEY = "88f36ead8b839ad3a1f898b43fb0bc9831bdb870912f16758b2852282c35ddcb"


def exchange(anchor,tree,n):
    # The second contact now carries the pulse. A measured first
    # difference t is the negative of the old first difference.
    # Later old differences are the new ones minus t, all modulo four.
    ref = int(tree[1,0])
    require(ref<n and ref!=anchor,"not an interchangeable pair")
    other = tree.copy()
    other[1,0] = anchor
    visited = 1
    for t in range(4):
        start = int(tree[1,1+(-t)%4])
        other[1,1+t] = start
        stack = [start]
        while stack:
            i = stack.pop()
            if i<=0:
                continue
            visited += 1
            for new in range(4):
                nxt = int(tree[i,1+(new-t)%4])
                other[i,1+new] = nxt
                stack.append(nxt)
    require(visited==len(tree)-1,"not all nodes exchanged")
    return ref,other


def run(mode):
    origin,key = fetch("origin66")
    old,proof = fetch("results66")
    require(key==KEY and proof==PRIOR and origin["source"]==hashes("origin66.py","origin.md"),
            "inputs")
    code,rank,law,key = load()
    require(key==origin["reader"],"image")
    exe = compile_engine()
    lut,_ = alphabet()
    totals = Counter()
    records = []
    for case,row in zip(cohort(old),origin["rows"],strict=True):
        group,i,W,D,k,_ = case
        require(row["public"]==digest([W,D,k]) and i==row["index"],"case")
        buf = prepare(W,D,code)
        cache = {}
        def call(ref,alpha):
            sig = digest([ref,alpha])
            if sig not in cache:
                cache[sig] = trial(exe,buf,2*len(W),len(D),k,rank,law,ref,alpha)
                z = cache[sig][0]
                totals.update(solves=1,inspections=z["labels"]+z["extra"],visits=z["visits"])
            return cache[sig]
        options = {digest(None):None}
        for path in (row["ordinary"],row["random"]):
            if path and path["arms"]:
                entry = row["ledger"][path["first"]]
                _,_,tag,loss = call(entry["work"]["ref"],None)
                require(tag==entry["plan"] and digest(loss)==entry["loss"],"pressure")
                scores = boost(loss,SCALE)
                options[digest(scores)] = scores
        distinct = set()
        for record in row["ledger"].values():
            if not record["work"]["ok"]:
                continue
            totals["complete"] += 1
            if record["plan"] in distinct:
                continue
            distinct.add(record["plan"])
            totals["unique"] += 1
            anchor = record["work"]["ref"]
            alpha = options[record["weights"]]
            z,tree,tag,_ = call(anchor,alpha)
            require(tag==record["plan"] and z["ok"],"recreate")
            if tree[1,0]>=len(D):
                totals["ineligible"] += 1
                continue
            new,other = exchange(anchor,tree,len(D))
            back,again = exchange(new,other,len(D))
            require(back==anchor and np.array_equal(tree,again),"not invertible")
            actual = replay(lut,W,D,k,new,other,0,"full")
            require(actual==record["outcome"],"cost or coverage changed")
            # Rerunning at the same new reference controls for the
            # possibility that this translation is just rediscovery.
            revised,alt,check,_ = call(new,alpha)
            if revised["ok"]:
                replay(lut,W,D,k,new,alt,0,"full")
            totals.update(swapped=1,failed_replan=1-revised["ok"],events=actual["events"],
                          verified=actual["located"],contacts=actual["contacts"],nodes=z["nodes"])
            records.append(dict(group=group,index=i,source=tag,old=anchor,new=new,
                                converted=digest(other.tolist()),events=actual["events"],
                                replan=check,found=revised["ok"]))
    require(totals["complete"]==102,"missing policy")
    print(totals,flush=True)
    seal("exchange66",dict(source=hashes("exchange66.py"),origin=KEY,rows=records,totals=totals),mode)


if __name__=="__main__":
    run(sys.argv[1])
