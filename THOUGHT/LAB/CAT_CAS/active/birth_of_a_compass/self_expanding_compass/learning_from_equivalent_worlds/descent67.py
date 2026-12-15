"""Test the sufficient condition for immediate returns on actual solver trajectories.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter
import sys
from source67 import require,hashes,seal,fetch,HERE
from worlds67 import panel,signature
from orbit67 import MAIN
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock)

LOCK = "27648b9a2e179fd9e6307b6dad93dfc6391234235563ebbd1d55d5a389162160"
WALKS = "dff806a62c1da8e4dba1a79d70b47f87077186c8e4aaa1323f600954f9bddbc4"


def proof():
    src = (HERE/"Descent.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    require(sha==LOCK and skeleton.count("<PROOF_SLOT:")==2,"lock")
    for left,right in (("E x y = E y x","E x y = E x y"),("w (i+k+2)","w (i+k+3)")):
        mutant = src.replace(left,right)
        require(mutant!=src and not verify_repair_preserves_lock(skeleton,mutant)[0],"mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:600],flush=True)
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Descent67.")==2 and "sorry" not in r.compiler_output,
            r.audit_errors)
    return r.certificate_sha256


def audit(W,D,k,path,cost):
    # A base/base edge. The last field resolves a tie at either end
    # by the other endpoint's original question index.
    def score(a,b):
        def value(w,j):
            x,y,z = D[j]
            return ((w>>x)&1)+((w>>y)&1)+2*((w>>z)&1)
        h = [0]*4
        for w in W:
            d = value(w,b)-value(w,a)
            h[d%4] += 1
            h[-d%4] += 1
        m = 2*len(W)
        prices = [3*(k-1)*v+m-v for v in h]
        cost.update(edge_scores=1,signed_counts=m)
        return sum(t*t for t in prices),max(prices),sum(v*v for v in h),a+b

    by = {v["a"]:v for v in path}
    events = []
    for v in path:
        if "b" not in v:
            continue
        a,b = v["a"],v["b"]
        u = by[b]
        ab = score(a,b)
        require(ab==score(b,a),"asymmetric")
        if "b" not in u:
            kind = "stopped"
        else:
            c = u["b"]
            bc = score(b,c)
            if a==c:
                kind = "return"
            else:
                require(ab!=bc,"unresolved tie")
                kind = "descent" if bc<ab else "ascent"
                cost[kind+("_retry" if u["failed"] else "_parent")] += 1
            cost.update(same=v["same"])
        cost[kind] += 1
        events.append([a,b,ab,kind])
    return events


def run(mode):
    sha = proof()
    o,key = fetch("orbit67")
    trial,tag = fetch("results67")
    require(key==WALKS and tag==MAIN and o["study"]==tag,"walk drift")
    totals,rows = Counter(),[]
    for case,r,start in zip(panel(),o["rows"],trial["rows"],strict=True):
        name,i,(W,D,k,a,_) = case
        path = r["path"]
        require((name,i,a)==(r["name"],r["i"],path[0]["a"]) and
                signature(W,D,k)==start["public"],"stream")
        trace = audit(W,D,k,path,totals)
        climbs = sum(e[-1]=="ascent" for e in trace)
        totals.update(paths_with_ascent=int(climbs>0))
        if r["period"]:
            totals.update(cycles=1,cycle_with_ascent=int(climbs>0))
            # Any cycle exceeding two would need at least one uphill move inside it.
            require(r["period"]==2 or any(e[-1]=="ascent" for e in trace[r["preperiod"]:]),"cycle")
        rows.append(trace)
    print(totals,flush=True)
    seal("descent67",dict(files=hashes("descent67.py","Descent.lean"),certificate=sha,walks=key,
                          totals=totals,rows=rows),mode)


if __name__=="__main__":
    run(sys.argv[1])
