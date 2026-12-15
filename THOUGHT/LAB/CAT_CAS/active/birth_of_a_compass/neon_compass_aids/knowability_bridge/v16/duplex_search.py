"""Choose a precomputation and dispatch policy using only prior formulas.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/duplex_search.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter_ns as now

import duplex_build as f
from duplex_build import d,b,p,digest,require,HERE
import compact_bench as prior
from compact_bench import search,g

CONFIGS={"seed":(0,8),"pairs":(1,0),"eager":(2,8),"dense":(3,8),"nine":(1,9),"adaptive":(1,8)}
KNOWN=json.loads((HERE/"compact_bench.json").read_bytes())
TIE=("adaptive","dense","eager","nine","seed","pairs")


def grouped(groups,seed):
    n=16641
    chunks=[]
    for i in range(groups):
        a=((n//3)*i//groups)*3
        u=((n//3)*(i+1)//groups)*3-a
        r=p.fixture(u,2*u,seed+i,"regular")
        chunks.append(r+p.np.sign(r)*a)
    return p.np.concatenate(chunks).astype("<i2",order="C")


def choose(metrics):
    # Within 2% prefer the short table and the exact cache-capacity rule.
    best=min(metrics.values())
    return next(k for k in TIE if metrics[k]<=best*1.02)


def scores(times):
    return {k:median(sum(job["verified"] for job in row) for row in rounds)
            for k,rounds in times.items()}


def schedule(new):
    count,words,regular,pairs,single=new.stats()
    kind=new.reason()
    require(kind in range(6) and new.path()==int(kind==1),"Selection report")
    if kind==1:
        require(count==2*pairs+regular and words==pairs+single and
                4*words+2*regular<=4399384,"Packed occupancy")
    return [kind,count,words,regular,pairs,single]


def run():
    start=now()
    jobs=list(prior.inputs())
    controls=KNOWN["rows"]
    require(all(digest(pkt)==r["packet"] for pkt,r in zip(jobs,controls,strict=True)),"Tuning set")
    modes=list(CONFIGS)
    clocks={k:[] for k in modes}
    built={k:[] for k in modes}
    images,plans={},{}
    for order in (modes,modes[::-1]):
        for k in order:
            with ExitStack() as stack:
                policy,width=CONFIGS[k]
                before=now()
                entry=f.Native(stack,policy=policy,width=width)
                built[k].append(now()-before)
                require(images.setdefault(k,entry.image)==entry.image,"Object changed")
                times=[]
                plan=[]
                for pkt,r in zip(jobs,controls,strict=True):
                    wire,proof,t=search.sample(entry.entry,pkt)
                    require(proof==r["proof"] and digest(wire)==r["frame"],"Tuning mismatch "+k)
                    plan.append(schedule(entry))
                    times.append(t)
                require(plans.setdefault(k,plan)==plan,"Schedule drift")
                clocks[k].append(times)
    summary=scores(clocks)
    winner=choose(summary)
    files=(Path(__file__),*(HERE/n for n in ("duplex_build.py","duplex_power.h","duplex_seed.h",
           "duplex_generator.json","compact_bench.json","compact_checked.py","compact_build.py",
           "compact_frontier.json","compact_limits.json")))
    return dict(scope="Host selection only. Previously measured inputs, two opposite orders.",
                configs={k:list(v) for k,v in CONFIGS.items()},winner=winner,images=images,
                cases=[r["packet"] for r in controls],plans=plans,times=clocks,scores=summary,build_ns=built,
                sources={v.name:digest(v.read_bytes()) for v in files},
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
