"""Measure one and two independent binary circuits through forty occupied slots.

FRAME: calibration
CONSTRUCTION INPUTS: restored single-job method and randomized opaque symbols
VERIFICATION INPUTS: independent rank, peak distinct register population and exact full scan count
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from random import Random
from time import perf_counter
import sys
from operator39 import solve, port, require, ACTIONS
from sessions39 import blocks, reference
from grade39 import cold, MODEL
from reader39 import sources, seal, ident


def scale(mode,recovered):
    (_,code),(rule,method,_),_ = recovered
    require(ACTIONS[method]=="ceil","split formula")
    records = []
    for n in (10,14,20,24,32,40):
        for count in (1,2):
            seed = 3950000+10*n+count
            rng = Random(seed)
            sizes = [n] if count==1 else [n//2,n//2]
            row = blocks(n,sizes,rng)
            if count==1:
                rng.shuffle(row)
            else:
                # Ensure the intact circuit crosses the cut. No within-half exit.
                row = [x for pair in zip(row[:n//2],row[n//2:],strict=True) for x in pair]
            expected = reference(row,0)
            require(expected==(count==1),"rank")
            x,op = port(row,0,seed)
            start = perf_counter()
            ok,bill,_,cut,peak,entries,site = solve(code,rule,method,x,op)
            elapsed = perf_counter()-start
            require(ok==expected and entries==bill[2]==op.calls and site==(0 if ok else 3),"solver")
            bound = (1<<cut)+(1<<(n-1-cut))-2
            require(peak==bound and cut==n//2, "bank size")
            # On a single circuit every subset avoiding the anchor is distinct.
            # On two circuits this is only a ceiling for the original scan.
            full = (1<<(n-1))-1
            parent = None
            if n<=14:
                parent = solve(code,rule,1,x,op)
                require(ok==parent[0] and (not ok or parent[4]==full),"parent")
            item = dict(n=n,components=count,seed=seed,row=ident(row),answer=ok,site=site,
                        bill=bill,cut=cut,peak=peak,cache=entries,uncut_bound=full,parent=parent)
            records.append(item)
            print("occupied",n,"circuits",count,"bank",peak,"calls",bill[2],"bill",sum(bill),
                  "elapsed",round(elapsed,3),flush=True)
    return seal("scale39.holo",mode,dict(reader=MODEL,rows=records,inputs=sources("scale39.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    scale(sys.argv[1],cold())
