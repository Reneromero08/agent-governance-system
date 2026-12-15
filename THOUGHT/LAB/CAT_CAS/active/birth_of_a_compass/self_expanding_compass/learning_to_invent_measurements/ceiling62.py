"""Separate the failure of a restricted menu from a limit of the instrument.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: all compatible interventions, the already graded wirings, reflected frames, exact forecasts and work counts
CARRIER: catalytic_tape
REPRO: python -B ceiling62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign changes, capped three-site measurements and small enumerated games
"""
from collections import Counter
from itertools import combinations
import sys
from source62 import require,fetch,seal,hashes
from capacity62 import solve,BLIND
from relative62 import candidates,simulate,encode,topology,load,READER
from blind62 import N,K,opening,sources

CAP = "4cdfe93ef851d02772b0e9056b42534cb29460b627f1f65162a5c721d8b8bc9f"


def search(W,legal,choices,work):
    for i,q in enumerate(choices,1):
        tree = solve(W,legal,q,work)
        if tree:
            report = simulate(tree,W,{w:w for w in W},set(legal),"relative",4)
            require(report["won"]==len(W),"false certificate")
            return dict(at=i,root=q,tree=tree,bill=report,work=work)
    return dict(at=None,work=work)


def run(mode):
    prev,tag = fetch("capacity62")
    plans,_ = fetch("plans62")
    require(tag==CAP and prev["prior"]==BLIND and prev["files"]==hashes("capacity62.py")
            and plans["sources"]==sources() and plans["reader"]==READER,"drift")
    code,old,key = load()
    require(key==READER,"reader")
    gen = topology()
    cases = []
    for j,(h,report) in enumerate(prev["records"]):
        if h>36 or report["learn"]["tree"]:
            continue
        wire,_,W = opening(gen,j)
        blocked = set(wire)
        legal = [encode(a) for a in combinations(range(N),3) if encode(a) not in blocked]
        cost = Counter()
        proposals = list(candidates(W,{w:w for w in W},N,K,code,old,blocked,0,cost))
        require(len(W)==h and proposals[0]==report["learn"]["first"],"changed question")
        outcome = search(W,legal,proposals,Counter())
        remaining = [q for q in legal if q not in proposals]
        fallback = None
        if not outcome["at"]:
            fallback = search(W,legal,remaining,Counter())
        print(j,h,len(proposals),outcome["at"],len(remaining),fallback and fallback["at"],
              fallback and fallback["work"]["attempts"],flush=True)
        cases.append(dict(index=j,h=h,proposals=proposals,setup=cost,learn=outcome,
                          remaining=len(remaining),other=fallback))
    require(len(cases)==6,"omission")
    seal("ceiling62",dict(parent=tag,files=hashes("ceiling62.py"),cases=cases),mode)


if __name__=="__main__":
    run(sys.argv[1])
