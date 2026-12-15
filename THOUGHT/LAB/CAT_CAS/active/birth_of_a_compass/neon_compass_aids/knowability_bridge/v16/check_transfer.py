"""Check both selected transfers, including every earlier packet category.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: check trace, preimage independence, switching layouts, admission and failure recovery after tuning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_transfer.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
import resource
from time import perf_counter_ns as now

import check_cavity as old
import check_transfer_steps as steps
import transfer_time as time_panel
import transfer_stage as stage
from transfer_stage import tune,require,digest
from transfer_build import read,HERE,g,DENSE
from transfer_tune import leaf

LAYOUTS=("dense","prefix","direct","packed","bitmap")


def candidates():
    policy=tune.selected()
    return dict(time_panel.candidates(policy),bitmap=(g.FAST,policy["speed"]))


def check_selected(stack,method):
    e=tune.Leaf(stack,method,"trace")
    probe=tune.Leaf(stack,method,"state")
    raw=read("check_transfer_steps")
    rows=[]
    for i,(problem,bethe,bp,temps) in enumerate(steps.inputs()):
        tape=leaf.old.initial(steps.SEED+i)
        for corrupt,skip in ((False,False),(False,True),(True,False),(True,True)):
            ans,history,_=leaf.old.Job(problem,tape,bethe,bp,temps,corrupt,skip,True).run(e)
            expected=raw["rows"][len(rows)]
            require(digest(history)==expected["trace"] and leaf.old.signature(ans)==expected["answer"],"Optimized step")
            rows.append(expected["trace"])
    problem=steps.prior.oracle.draw(steps.SEED,5,21)
    expected=raw["exposure"]["methods"][tune.settings(method)[0]]["first"]
    for tape in steps.substitutions():
        answer,states=leaf.snapshot(probe,problem,tape,3,4)
        require(answer[1]==tape and digest(states)==expected,"Optimized tape dependence")
    return dict(trace=e.info,probe=probe.info,clean_state=expected,checked=len(rows))


def check_panel(engines,panel,name):
    packets=[]
    for i,row in enumerate(read(name)["rows"]):
        job,problem=panel.fixture(i)
        require(row["packet"]==digest(job.pkt),"Operand")
        for engine in engines.values():
            answer,_=engine.invoke(job)
            require(old.base.hashes(answer)==row["answers"] and
                    old.panel.verify(job,problem,answer[0],row["shape"][-1])==row["report"],"Panel drift")
        packets.append(row["packet"])
    return packets


def run():
    start=now()
    plans=candidates()
    prior=read("check_cavity")
    matched=read("transfer_time")
    with ExitStack() as stack:
        methods=sorted(set(key for _,key in plans.values()))
        observed={key:check_selected(stack,key) for key in methods}
        recovery={key:stage.exercise(stage.Checked(stack,key)) for key in methods}
        engines={name:tune.Candidate(stack,*plans[name]) for name in LAYOUTS}
        images={k:e.info for k,e in engines.items()}
        require(all(images[k]==matched["images"][k] for k in LAYOUTS[:-1]),"Different callbacks")
        direct=old.packets4(engines)
        require(direct==prior["direct"],"Direct jobs")
        bad=[]
        for data in old.bad4():
            require(all(e.entry[1](4,data,len(data))==0 for e in engines.values()),"Invalid direct packet")
            bad.append(digest(data))
        require(bad==prior["bad"],"Refusal set")
        same,rejected=old.base.unchanged(engines)
        base=read("check_basis")
        require(same==base["unchanged"] and rejected==base["rejected"],"Prior jobs")
        cubes=[]
        for i,case in enumerate(base["cubes"]):
            job,data=old.base.cube(i)
            for e in engines.values():
                answer,_=e.invoke(job)
                g.check(job.code,data,answer[0],True)
                require(old.base.details(job,data,answer)==case["corrected"],"Cube")
            cubes.append(case["packet"])
        packets=[]
        for i,row in enumerate(read("multiplicity_time")["rows"]):
            job,data=old.previous.fixture(i)
            for e in engines.values():
                answer,_=e.invoke(job)
                require(old.base.hashes(answer)==row["answers"] and
                        g.check(job.code,data,answer[0],row["shape"][-1])==row["report"],"Grouped")
            packets.append(row["packet"])
        packets+=check_panel(engines,old.panel,"cavity_time")
        require(packets==prior["packets"],"Past cases")
        packets+=check_panel(engines,time_panel,"transfer_time")
    files=("check_transfer.py","transfer_stage.py","check_transfer_steps.json","transfer_time.json",
           "check_cavity.py","cavity_stage.py","check_cavity.json","cavity_guest_plan.json")
    return dict(plans=plans,images=images,observed=observed,recovery=recovery,direct=direct,bad=bad,
                unchanged=len(same),rejected=len(rejected),cubes=cubes,packets=packets,elapsed_ns=now()-start,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={k:digest((HERE/k).read_bytes()) for k in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
