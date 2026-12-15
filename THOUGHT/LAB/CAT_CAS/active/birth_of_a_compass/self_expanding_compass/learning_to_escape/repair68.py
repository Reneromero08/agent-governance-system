"""Show two indistinguishable response tapes, then alter only pin order.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter
import sys
import numpy as np
from source68 import require,fetch,hashes,seal,digest
from run68 import load,KEY
from play68 import new
from policy68 import loss as marks
from worlds68 import draw,signature
from bound68 import lower
from geometry66 import sites,signatures,detect,propose
from control66 import matrix
from audit66 import verify

LOCK = "442fce6513682accbf259bdc38d33c6c46d8f4f32b702d0b428e367e0c0c90ed"


def tape(W,D,a,gains,lut,bits,bad):
    (x,y,off,missing), = bad
    require(x%2==0 and y==x+1 and off==0,"not opposite signs")
    raw = signatures(bits,D,gains)
    special = np.flatnonzero((raw[x]!=raw[y]).any(axis=1)).tolist()
    require(len(special)==3-missing<=2,"support")
    word = W[x//2]
    # A single exceptional contact can differ by a half turn. Give the
    # first one to the positive world and the second to the negative.
    # Tests on both gains are counterfactual. No contact may be reused.
    def absolute(j,g):
        b,c,d = D[j]
        return (1+g)*((word>>b)&1)+((word>>c)&1)+2*((word>>d)&1)
    def shift(h,j,value):
        return 2 if special[h:h+1]==[j] and value%2 else 0
    ref = absolute(a,0)
    replies = []
    for j in range(len(D)):
        if j==a:
            continue
        for g in (0,1):
            probe = absolute(j,g)
            u,v = [int(lut[h,ref,shift(h,a,ref),probe,shift(h,j,probe)]) for h in (0,1)]
            require(u==v,"separating probe")
            replies.append(u)
    return dict(word=word,exceptions=special,replies=replies)


def run(mode):
    prior,token = fetch("extend68")
    require(token==LOCK,"wrong cohort")
    engine,p,law,_,code,key,_ = load()
    require(key==KEY,"wrong image")
    config,sep,lut = engine[1],engine[3],engine[4]
    gains = matrix(config)
    work,scan = Counter(),Counter()
    rows = []
    for r in prior["rows"]:
        i = r["i"]
        W,D,k,a,cost = draw("linked",i)
        original = signature(W,D,k)
        bits = sites(W,D)
        bad = detect(bits,D,gains,sep,scan)
        require(list(map(list,bad))==r["collisions"],"prior disagreement")
        witness = tape(W,D,a,gains,lut,bits,bad)
        Q,edits,remaining = propose(bits,D,gains,sep,bad,scan,3)
        require(all(sorted(x)==sorted(y) for x,y in zip(D,Q,strict=True)),"new triple")
        require(signature(W,D,k)==original and lower(W,Q)==lower(W,D),"changed input")
        scan.update(verify(W,Q,sep,config,remaining))
        arena,first,T = new(engine,(W,Q,10,a,cost),p,law,work)
        row = dict(i=i,public=original,witness=witness,collisions=bad,anchor=a,
                   anchor_changed=int(tuple(D[a])!=tuple(Q[a])),edits=edits,
                   remaining=remaining,menu=signature(W,Q,10),first=first)
        chosen = first
        if not first["work"]["ok"]:
            action,chosen,T = arena.action(a,marks(first,len(D)),code,"policy",first)
            row["retry"] = action
        row["solved"] = int(bool(chosen and chosen["work"]["ok"]))
        if row["solved"]:
            e = chosen["events"]
            require(not remaining and e["wrong"]==e["refused"]==0 and
                    e["events"]==e["correct"]==e["located"] and
                    e["max_depth"]==lower(W,Q)["minimum"]==11,"verification")
            row.update(events=e,tree=digest(T.tolist()))
        rows.append(row)
        print(i,a,witness["exceptions"],len(witness["replies"]),edits,remaining,
              row["anchor_changed"],row["solved"],row.get("events",{}),flush=True)
    print(work,scan)
    seal("repair68",dict(inputs=hashes("repair68.py"),source=token,reader=key,
                         rows=rows,work=work,scan=scan),mode)


if __name__=="__main__":
    run(sys.argv[1])
