"""Compare solver transfers with identical full packet and witness checks.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure both transfer policies on fresh full-work and early-stop packets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/transfer_time.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
import resource
from time import perf_counter_ns as now

import cavity_time as p
from cavity_time import op,oracle,cg,Direct,z,g,require,digest,read,native,HERE,DENSE
from cavity_tradeoff import ratios
import transfer_tune as tune

SEED=0x6ac77010
CASES=((4,600,4096,True),(11,122,523,True),(14,109,496,True),(22,162,729,True),
       (24,180,800,True),(29,199,877,True),(40,227,1030,True),
       (11,97,334,False),(14,122,402,False),(22,143,485,False),(24,169,537,False),
       (29,201,687,False),(40,238,878,False))
NAMES=("r2","offset","dense","prefix","direct","packed")
GROUPS={"all":range(13),"six":range(1,7),"easy":range(7,13),"direct":[0]}


def candidates(mode):
    require(mode=={"speed":"fused_cache_16.inline","compact":"fused_input_14.inline"},"Policy changed")
    return dict(dense=(DENSE,mode["speed"]),prefix=(g.SMALL,mode["speed"]),
                direct=(g.SMALL,"fused_input_16.inline"),packed=(g.SMALL,mode["compact"]))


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
    packet=op.packet(code,body,seed,"transfer"+str(seed))
    return (Direct if code==4 else native.Job)(packet,unseeded=i%2==0),problem


def summary(rows):
    return {k:{name:ratios(rows,k,"r2",ids,"verified") for name,ids in GROUPS.items()} |
            {"vs_offset":ratios(rows,k,"offset",GROUPS["all"],"verified"),
             "callback":ratios(rows,k,"r2",GROUPS["all"],"callback")} for k in NAMES}


def run():
    start=now()
    mode=tune.selected()
    options=candidates(mode)
    record=read("check_cavity")
    rows,jobs=[],[]
    engines,build,images={},{},{}
    with ExitStack() as stack:
        for k in NAMES:
            mark=now()
            if k=="r2":
                e=p.Control(stack,k)
                require(e.info==read("cavity_time")["images"][k],"Changed reference")
            elif k=="offset":
                e=cg.Candidate(stack,DENSE,"signed")
                require(e.info==record["images"][DENSE],"Changed previous build")
            else:
                e=tune.Candidate(stack,*options[k])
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
    pins=("transfer_tune.json","check_cavity.json","cavity_time.json","cavity_time.py","cavity_tradeoff.py","transfer_time.py")
    return dict(rows=rows,mode=mode,orders=schedule(),stats=summary(rows),images=images,build_ns=build,
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={k:digest((HERE/k).read_bytes()) for k in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
