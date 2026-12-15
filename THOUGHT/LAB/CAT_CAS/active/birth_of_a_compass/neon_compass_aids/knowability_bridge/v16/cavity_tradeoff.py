"""Confirmation timings for the three storage layouts on a second panel.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure time and space jointly, including a guarded path with no expanded tables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/cavity_tradeoff.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
import resource
from statistics import median
from time import perf_counter_ns as now

import cavity_time as p
from cavity_time import op,oracle,cg,Direct,z,g,require,digest,read,native,HERE,DENSE

SEED=0x538013A0
CASES=((4,519,3151,True),(11,92,451,True),(14,101,502,True),(22,131,607,True),
       (24,183,845,True),(29,166,783,True),(40,232,1079,True),
       (11,82,361,False),(14,134,490,False),(22,171,624,False),(24,182,582,False),
       (29,213,796,False),(40,229,813,False))
NAMES=("r2","compiled",DENSE,g.FAST,g.SMALL,"no_table")
GROUPS={"all":range(13),"six":range(1,7),"easy":range(7,13),"direct":[0]}


def schedule():
    return [[NAMES[(j+i)%6] for j in (0,1,5,2,4,3)] for i in range(6)]


def fixture(i):
    code,n,m,hard=CASES[i]
    seed=SEED+i
    problem=None
    if code==4:
        problem=oracle.draw(seed,n,m,True,False)
        body=oracle.pack(problem,32,32)
    else:
        body=z.phase.problem(code,n,m,seed,hard)
    packet=op.packet(code,body,seed,"cv_memory"+str(seed))
    return (Direct if code==4 else native.Job)(packet,unseeded=i%2==0),problem


def ratios(rows,key,base,indices,field):
    draws=[sum(rows[i]["ns"][base][j][field] for i in indices)/
           sum(rows[i]["ns"][key][j][field] for i in indices) for j in range(6)]
    return dict(rounds=draws,median=median(draws))


def summary(rows):
    return {k:{name:ratios(rows,k,"r2",ids,"verified") for name,ids in GROUPS.items()} |
            {"vs_compiled":ratios(rows,k,"compiled",GROUPS["all"],"verified"),
             "callback":ratios(rows,k,"r2",GROUPS["all"],"callback")} for k in NAMES}


def run():
    start=now()
    mode=p.chosen()
    record=read("check_cavity")
    rows,jobs=[],[]
    engines,build,images={},{},{}
    with ExitStack() as stack:
        for k in NAMES:
            mark=now()
            if k in ("r2","compiled"):
                e=p.Control(stack,k)
                require(e.info==read("cavity_time")["images"][k],"Changed reference")
            elif k=="no_table":
                e=cg.Candidate(stack,g.SMALL,"interp")
            else:
                e=cg.Candidate(stack,k,mode)
                require(e.info==record["images"][k],"Changed guarded build")
            engines[k]=e
            images[k]=e.info
            build[k]=now()-mark
        for i,shape in enumerate(CASES):
            mark=now()
            job,problem=fixture(i)
            rows.append(dict(shape=list(shape),seed=SEED+i,generation_ns=now()-mark,unseeded=i%2==0,
                             packet=digest(job.pkt),ns={k:[] for k in NAMES}))
            jobs.append((job,problem))
        for order in schedule():
            for row,(job,problem) in zip(rows,jobs,strict=True):
                original=None
                for k in order:
                    begin=now()
                    reply,callback=engines[k].invoke(job)
                    done=now()
                    report=p.verify(job,problem,reply[0],row["shape"][-1])
                    end=now()
                    require(end>done and done-begin>=callback>0,"Timer")
                    if original is None:
                        original=reply
                    ids=list(map(digest,reply))
                    require(reply==original and ids==row.setdefault("answers",ids) and
                            report==row.setdefault("report",report),"Changed "+str((row["shape"],k)))
                    row["ns"][k].append(dict(verified=end-begin,callback=callback,reader=end-done))
    pins=("cavity_search.json","check_cavity.json","cavity_time.json","cavity_time.py","cavity_tradeoff.py")
    return dict(rows=rows,mode=mode,orders=schedule(),stats=summary(rows),images=images,build_ns=build,
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={k:digest((HERE/k).read_bytes()) for k in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
