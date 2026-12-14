"""Replay every collision in the unalignable circuit without revising its score.

FRAME: readout
OFF-FRAME: independent logical scoring on already sealed equivalence families
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption
"""
from collections import defaultdict
from itertools import combinations
import json

from score_hidden import (ROOT,PIN,build,settings,shuffle,actions,replay,check,
                          unpack,indices,verify,sha256)


def main():
    raw = (ROOT/"predictions.holo").read_bytes()
    check(sha256(raw).hexdigest()==PIN,"Changed predictions")
    rows = json.loads(raw)["geometry"]["coordinates"]["rows"]
    scores = json.loads((ROOT/"scores.json").read_bytes())
    i, = [k for k,r in enumerate(scores["rows"]) if r["status"]=="alignment_failed"]
    row = rows[i]
    target = build(settings()[i],strip=False)
    cols = actions(target)
    public = unpack(row["columns"],row["width"])
    _,coords = shuffle(i,len(public),row["width"])
    check(row["character"] is None and row["order"] is None,"Expected refusal")
    witnesses,scans = verify(public,row,scores["rows"][i]["rank"],None)
    inv = {j:k for k,j in enumerate(coords)}
    groups = defaultdict(list)
    for j,(x,_) in enumerate(cols):
        groups[sum(1<<inv[b] for b in indices(x))].append(j)
    check(len(groups)==len(public) and set(groups)==set(public),"Lost a signature")
    gaps = [(k,a,b) for k,x in enumerate(public) for a,b in combinations(groups[x],2)]
    patterns = [p for k,a,b in gaps for p in ([a],[b],[],[a,b])]
    det,log = replay(target,list(range(len(cols))),patterns)
    for j,(k,a,b) in enumerate(gaps):
        u,v,w,z = range(j*4,j*4+4)
        check((det[u]==det[v]).all() and (det[w]==det[z]).all() and not det[z].any()
              and log[u]!=log[v] and log[w]!=log[z],"Expected opposite outcomes")
    check(witnesses==236 and scans==0 and len(gaps)==16,"Changed failure signature")
    print("Public index and two full model indices",gaps,flush=True)


if __name__=="__main__":
    main()
