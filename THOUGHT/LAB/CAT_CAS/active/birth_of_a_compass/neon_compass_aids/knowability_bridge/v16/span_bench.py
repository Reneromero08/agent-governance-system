"""Compare four immutable solver images on a second clustered panel.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare matched OP63 calls on unseen formulas across the storage boundary
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/span_bench.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter_ns as now

import span24 as v
from span24 import bench,tune,u,f,b,d,HERE,require,digest
from research import read

SEED=0x536a4000
PANEL=("regular","random",8,32,48,64,96,128,256,512)
NAMES=("tables","checked","single","span")
# Each set of four orders balances position and ordered immediate predecessors.
ORDERS=tuple(tuple(NAMES[(j+i)%4] for j in row) for row in ((0,1,3,2),(0,3,1,2)) for i in range(4))


def jobs():
    for i,g in enumerate(PANEL):
        n=20256 if g=="random" else 16641
        seed=SEED+i
        rows=tune.grouped(g,seed) if isinstance(g,int) else tune.g.solver.problem(n,33282,seed,g)
        yield b.packet(n,rows,seed)


def ratios(rows):
    def timing(k,scope):
        def sums(method,subset):
            return [sum(job["ns"][method][j][scope] for job in subset) for j in range(len(ORDERS))]
        def rate(subset):
            return [x/y for x,y in zip(sums(k,subset),sums("span",subset),strict=True)]
        batch=rate(rows)
        return dict(batch=batch,median=median(batch),per_job=[median(rate([r])) for r in rows],
                    totals={key:median(sums(key,rows)) for key in (k,"span")},
                    displaced=median(rate([r for r in rows if r["single"][0] in (4,5)])))
    return {k:{scope:timing(k,scope) for scope in ("verified","callback")} for k in NAMES[:-1]}


def run():
    from collections import Counter
    for block in (ORDERS[:4],ORDERS[4:]):
        require(len(set(block))==4 and all(set(x)==set(NAMES) for x in block)
                and all(set(column)==set(NAMES) for column in zip(*block,strict=True))
                and Counter((x,y) for row in block for x,y in zip(row,row[1:]))==
                Counter((x,y) for x in NAMES for y in NAMES if x!=y),"Order balance")
    require(len(set(ORDERS))==8,"Repeated trial order")
    start=now()
    mode,expected=bench.choice()
    seen={r["packet"] for r in d.PRIOR["cases"]+read("compact_search")["held"]["rows"]+
          tune.KNOWN["rows"]+bench.study.REFERENCE["rows"]+read("uniform_bench")["rows"]}
    with ExitStack() as stack:
        t0=now()
        tables,ref=b.native(stack)
        t1=now()
        checked=f.old.Native(stack)
        t2=now()
        single=u.Native(stack,eager=mode)
        t3=now()
        span=v.Native(stack)
        t4=now()
        require(ref==d.PRIOR["images"]["main"] and checked.image==f.TEST["alternating"]["images"]["main"]
                and single.image==expected,"Baseline drift")
        methods=dict(tables=tables,checked=checked.entry,single=single.entry,span=span.entry)
        rows=[]
        for i,pkt in enumerate(jobs()):
            require(digest(pkt) not in seen,"Input reuse")
            seen.add(digest(pkt))
            times={k:[] for k in NAMES}
            result=plan=None
            for order in ORDERS:
                for k in order:
                    wire,proof,ns=tune.search.sample(methods[k],pkt)
                    if result is None:
                        result=wire,proof
                    require(result==(wire,proof),"Frame disagreement")
                    times[k].append(ns)
                for entry in (checked,single,span):
                    entry.guard.verify()
                current=[bench.study.schedule(single),v.schedule(span)]
                if plan is None:
                    plan=current
                require(current==plan,"Changed dispatch")
            rows.append(dict(case=PANEL[i],seed=SEED+i,packet=digest(pkt),frame=digest(wire),
                        proof=proof,single=plan[0],span=plan[1],ns=times,
                        support=json.loads(wire.splitlines()[1])["shape"]))
    files=(Path(__file__),*(HERE/k for k in ("span24.py","span24.h","duplex_frontier.py",
            "duplex_frontier.json","uniform_bench.json","check_uniform24.json")))
    return dict(scope="Native S631 on prepared packets. Four solvers and two balanced blocks per input.",
                images=dict(tables=ref,checked=checked.image,single=single.image,span=span.image),
                build_ns=[t1-t0,t2-t1,t3-t2,t4-t3],orders=[list(t) for t in ORDERS],
                sources={p.name:digest(p.read_bytes()) for p in files},rows=rows,summary=ratios(rows),
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
