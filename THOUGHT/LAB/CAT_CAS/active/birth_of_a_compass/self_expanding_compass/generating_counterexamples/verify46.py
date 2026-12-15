"""Independently check discarded contradictions and pairwise prediction gaps.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run46.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test forgetting using the worlds an incomplete rule can generate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from itertools import product
from math import lcm
from collections import Counter

from link46 import fetch, require, historical, masked_replay, pick, transform, PRIMARY
from rivals46 import select, candidates, audit, project
from measure46 import SEED, WINDOW
from peer45 import window
from trial45 import vote
from run46 import settings, START, COUNT, schedules, LONG, EXPOSED


def rejected(xs,r):
    # From the OpenCode Go Flash audit. Ignore unknown observations and cells.
    out = []
    for t in range(min(r["start"],len(xs))):
        q,j = divmod(t-len(xs),len(r["cycle"]))
        cell = r["cycle"][j]
        if not xs[t] or not cell:
            continue
        expected = -cell if r["p"]==-1 and q%2 else cell
        if xs[t]!=expected:
            out.append(t)
    return out


def period(r):
    return len(r["cycle"])*(2 if r["p"]<0 else 1)


def pred(r,k):
    q,j = divmod(k,len(r["cycle"]))
    x = r["cycle"][j]
    return -x if r["p"]<0 and q%2 else x


def gap(a,b):
    # Flash's finite test for a definite disagreement, not for equal support.
    for k in range(lcm(period(a),period(b))):
        if pred(a,k)*pred(b,k)<0:
            return k
    return None


def regression():
    assert rejected([1,1,0,-1],dict(cycle=[1,-1],p=1,start=3))==[1]
    assert rejected([1,1,1,1],dict(cycle=[1,-1],p=-1,start=4))==[1,2]
    assert gap(dict(cycle=[0,1],p=-1),dict(cycle=[1],p=1))==3
    assert gap(dict(cycle=[1,0],p=1),dict(cycle=[1,-1],p=1)) is None
    laws = [dict(cycle=c,p=p) for d in range(1,4) for c in product((-1,0,1),repeat=d)
            for p in (-1,1)]
    for a,b in product(laws,repeat=2):
        target = next((i for i in range(period(a)*period(b)) if project(a,i)*project(b,i)<0),None)
        require(target==gap(a,b),"joint period")
    print("joint pairs",len(laws)**2)


def inspect(seed,orders,source,code,rule,ranking):
    # Rebuild the seed only. Independently count conflicts, verify the
    # winning law and identify which future offset could distinguish it.
    material = window(seed,code,rule,WINDOW)
    memory = ((4,1,1,0),18)
    for name,sides in orders:
        _,book = pick(material,sides[LONG-WINDOW:LONG])
        _,rows,_ = masked_replay(book[:SEED],(16,96,56,1))
        xs = [transform((vote(a,s),(a,1024+s,2048+f)),(1027,2085)) for a,s,f in rows]
        pool,_ = candidates(xs,*memory)
        hits = [r["hits"] for r in pool]
        for r in pool:
            require(len(rejected(xs,r))==audit(xs,r)["contradictions"],"old evidence")
        chosen,_,receipt = select(xs,memory,ranking)
        expected = source[name]["notes"]["learned"]
        require(receipt==expected["selection"] and (not chosen or
                (chosen["p"],len(chosen["cycle"]))==(expected["phase"],expected["width"])),
                "different decision")
        if not pool:
            continue
        before = hits.index(max(hits))
        after = max(range(len(pool)),key=lambda j:(
                    hits[j]-ranking[1]*len(rejected(xs,pool[j])),hits[j]))
        require(pool[after]["cycle"]==chosen["cycle"] and
                int(before!=after)==receipt["changed"],"incorrect rank")
        if before!=after:
            yield name,rejected(xs,pool[before]),rejected(xs,chosen),gap(pool[before],chosen)


def verify():
    regression()
    packets,ref = fetch("predictions46")
    score,_ = fetch("scores46")
    ranking = settings()["learned"]
    require(score["source"]==ref and ranking[0]=="contradictions","packet lineage")
    code,rule,*_ = historical()
    seed = EXPOSED+190
    diagnostic = list(inspect(seed,[(n,s) for n,s in schedules(seed) if n=="word"],
                              dict(word=packets["prior"]),code,rule,ranking))
    require(diagnostic and diagnostic[0][1:3]==([17],[]),"missing witness")
    print("exposed",diagnostic)
    counts = Counter()
    for i,bag in enumerate(packets["archive"]):
        seed = START+10*i
        for name,old_bad,new_bad,offset in inspect(seed,schedules(seed),bag,code,rule,ranking):
            counts[name] += 1
            counts["no_direct_gap"] += offset is None
    for name in (*PRIMARY,"alias","change","late","fair"):
        require(counts[name]==score["totals"][name+"/learned"]["changed"],"wrong count")
    print("all seed rankings",7*COUNT,"switches",counts)


if __name__=="__main__":
    verify()
