"""Blind comparison of full, compact and checked compact OP63 on the host.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve the complete OP63 witness with no new static scratch bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/compact_bench.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
import itertools
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter_ns as now

import compact_checked as checked
import compact_search as search
from compact_search import b,g,d,digest,require,HERE,PRIOR

SEED=0x434e8030
ORDERS=tuple(itertools.permutations(("old","compact","checked")))
SHAPES=search.FRESH


def inputs():
    for i,(n,m,kind) in enumerate(SHAPES):
        seed=SEED+i
        yield b.packet(n,g.solver.problem(n,m,seed,kind),seed)


def summary(rows):
    ans={}
    for a,b_ in (("old","checked"),("compact","checked")):
        metrics={}
        for name in ("callback","verified"):
            def values(k):
                return [sum(r["times"][k][i][name] for r in rows) for i in range(len(ORDERS))]
            def ratios(l,r):
                return [x/y for x,y in zip(l,r,strict=True)]
            def pairs(row):
                return ratios(*([t[name] for t in row["times"][k]] for k in (a,b_)))
            left,right=values(a),values(b_)
            batch=ratios(left,right)
            metrics[name]=dict(batch=batch,median=median(batch),shapes=[median(pairs(r)) for r in rows],
                               baseline_ns=median(left),candidate_ns=median(right))
        ans[a]=metrics
    return ans


def run():
    before=now()
    selected=json.loads((HERE/"compact_search.json").read_bytes())
    require(selected["selection"]["config"][selected["selection"]["winner"]]==list(d.DEFAULT),"Selection")
    past={x["packet"] for x in selected["held"]["rows"]+PRIOR["cases"]}
    with ExitStack() as stack:
        start=now()
        old,orig=b.native(stack)
        orig_done=now()
        new=d.Native(stack)
        new_done=now()
        secure=checked.Native(stack)
        end=now()
        require(orig==PRIOR["images"]["main"] and new.image==selected["held"]["new"],"Control images")
        entries=dict(old=old,compact=new.entry,checked=secure.entry)
        rows=[]
        for j,pkt in enumerate(inputs()):
            require(digest(pkt) not in past,"Holdout overlap")
            expected=None
            times={k:[] for k in entries}
            for order in ORDERS:
                for k in order:
                    wire,proof,t=search.sample(entries[k],pkt)
                    if expected is None:
                        expected=wire,proof
                    require((wire,proof)==expected,"Unequal job")
                    times[k].append(t)
            require(new.stats()==secure.stats(),"Plan drift")
            rows.append(dict(packet=digest(pkt),frame=digest(wire),proof=proof,seed=SEED+j,shape=list(SHAPES[j]),
                             counters=new.stats(),times=times))
        files=(Path(__file__),*(HERE/n for n in ("compact_checked.py","compact_search.json")))
        return dict(scope="x86-64 host only, all six execution orders, same packet and proof check",
                    orders=[list(o) for o in ORDERS],images=dict(old=orig,compact=new.image,checked=secure.image),
                    build_ns=[orig_done-start,new_done-orig_done,end-new_done],rows=rows,summary=summary(rows),
                    sources={p.name:digest(p.read_bytes()) for p in files},elapsed_ns=now()-before,
                    max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
