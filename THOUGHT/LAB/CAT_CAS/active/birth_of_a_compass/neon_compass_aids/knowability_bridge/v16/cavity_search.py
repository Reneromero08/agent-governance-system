"""Select a live-tape schedule before any held timing is collected.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: test exact table sizes on blind signed triples and measure the clean ablation separately
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/cavity_search.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
import random
import resource
from statistics import median
from time import perf_counter_ns as now

import cavity_leaf as leaf
import cavity_oracle as oracle
from cavity_build import HERE,MODES,EXTRA,digest,read,require,z

TRAIN=((31,145,8,8,4),(91,384,19,13,4),(217,880,16,16,6),(501,2051,22,26,4))
HELD=((23,105,13,11,4),(134,593,24,24,4),(260,1201,19,29,6),
      (395,1896,32,24,4),(520,3200,16,16,6),(600,4096,28,36,4))
SEED=0x39748861
NAMES=("r2",*MODES,*("clean_"+mode for mode in MODES))


def panel(shape,seed,engines,rounds):
    rows=[]
    order=list(engines)
    for i,(n,m,a,b,t) in enumerate(shape):
        generation=now()
        problem=oracle.draw(seed+i,n,m,True,False)
        tape=leaf.initial(seed+i)
        job=leaf.Job(problem,tape,a,b,t)
        record=dict(seed=seed+i,shape=[n,m,a,b,t],generation_ns=now()-generation,
                    input=digest(oracle.pack(problem,a,b)+tape),
                    times={k:[] for k in order},orders=[])
        rng=random.Random(seed+i)
        ref=job.run(engines["r2"])[0]
        require(ref[0][2]>=1 and ref[1]==tape and oracle.errors(problem[1],ref[0][3:])==ref[0][2],"Reference")
        record["answer"]=leaf.signature(ref)
        for turn in range(rounds):
            if turn%2==0:
                rng.shuffle(order)
            else:
                order.reverse()
            record["orders"].append(order.copy())
            for k in order:
                begin=now()
                result,_,elapsed=job.run(engines[k])
                require(result==ref and oracle.errors(problem[1],result[0][3:])==result[0][2],"Wrong answer")
                record["times"][k].append([elapsed,now()-begin])
        rows.append(record)
    return rows


def stats(rows):
    def compute(key,index):
        totals=[sum(r["times"][key][j][index] for r in rows) for j in range(len(rows[0]["orders"]))]
        ref=[sum(r["times"]["r2"][j][index] for r in rows) for j in range(len(totals))]
        speed=[a/b for a,b in zip(ref,totals,strict=True)]
        cases=[median(x[index]/y[index] for x,y in zip(r["times"]["r2"],r["times"][key],strict=True)) for r in rows]
        return dict(ns=totals,speed=speed,median=median(speed),by_case=cases)
    return {k:dict(leaf=compute(k,0),checked=compute(k,1)) for k in rows[0]["times"]}


def choose(training):
    scores=stats(training)
    # Exclude the clean ablation. Within three percent of the best
    # median numerical speed, prefer the smallest immutable expansion.
    best=max(scores[k]["leaf"]["median"] for k in MODES)
    return next(k for k in MODES if scores[k]["leaf"]["median"]>=0.97*best)


def chosen():
    obj=read("cavity_search")
    for k,v in obj["sources"].items():
        z.build.pin(HERE/k,v)
    require(choose(obj["training"])==obj["mode"] and stats(obj["held"])==obj["summary"],"Selection")
    return obj["mode"]


def run():
    start=now()
    builds={}
    engines={}
    with ExitStack() as stack:
        for key in NAMES:
            mark=now()
            engines[key]=leaf.Leaf(stack,key.removeprefix("clean_"),not key.startswith("clean_"))
            builds[key]=dict(**engines[key].info,ns=now()-mark)
        training=panel(TRAIN,SEED,engines,4)
        mode=choose(training)
        selected=dict.fromkeys(("r2","interp",mode,"clean_"+mode))
        held=panel(HELD,SEED+2000,{k:engines[k] for k in selected},6)
    files=["check_cavity_steps.json",*read("check_cavity_steps")["sources"]]
    for k,v in read("check_cavity_steps")["sources"].items():
        z.build.pin(HERE/k,v)
    return dict(mode=mode,training=training,held=held,build=builds,summary=stats(held),
                training_summary=stats(training),extra_rodata=dict(zip(MODES,EXTRA,strict=True)),
                sources={k:digest((HERE/k).read_bytes()) for k in (*files,"cavity_search.py")},
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
