"""Select a bounded witness repair and confirm it inside the extended solver.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure fully verified status on fresh instances with a fixed search policy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed triples and bounded certificate search
CARRIER: catalytic_tape
GEOMETRY: both extended arrays, reused pivot space and 48 extra output bytes
TAPE-NATIVE LOOP: seal the original outputs, repair a witness with no further tape access and verify both arrays
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_repair.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import ctypes as c
import json
import os
from pathlib import Path
import re
import resource
import struct
import subprocess
from time import perf_counter_ns as now

import repair
from repair import p,solver,HERE,U32,PTR,digest,require,np,PRIOR,LEVELS,LIMIT,STATUS

START=0x52455000
HELD=((520,3200,"random"),(16641,16641,"regular"),(16641,16641,"random"),
      (16641,33282,"regular"),(16641,16641,"cube"),(32766,32766,"regular"),(32766,32766,"random"))
COMBINE=r"""
int sp_complete(uint32_t n,uint32_t m,const int16_t *lit,uint32_t bytes,uint32_t *work,uint32_t words,
                PowerTerm *terms,PowerCell *cells,uint32_t cap,uint32_t *meta,
                volatile uint32_t *t,volatile uint32_t *kill,uint32_t length,uint32_t bethe,uint32_t bp,
                uint32_t *out,int8_t *witness,int32_t *trace) {
    int rc=sp_solve(n,m,lit,bytes,work,words,terms,cells,cap,meta,t,kill,length,bethe,bp,out,witness,trace);
    if (rc!=1) return rc;
    rc=sp_certify(n,m,lit,bytes,work,words,witness,out+12,@DEPTH@U,@LIMIT@U);
    if (rc<0 || out[4]!=out[12] || cav_count_unsat(m,witness)!=out[13]) return -24;
    return rc+1;
}
"""


def code(depth):
    require(depth in LEVELS,"Unregistered search depth")
    body=COMBINE.replace("@DEPTH@",str(depth)).replace("@LIMIT@",str(LIMIT))
    return solver.sp.source()+"\n"+(HERE/"sparse_repair.h").read_text()+"\n"+body


def compile_solver(stack,depth):
    src=code(depth)
    p.ritz.compile_unit(src)
    opts=[k for k in p.ritz.flags() if k!="-Werror"]
    proc=subprocess.run(["gcc","-pipe",*opts,"-Wstack-usage=1","-S","-o","-","-x","c","-"],input=src,
                        text=True,capture_output=True,check=True,cwd=HERE,env=dict(os.environ,LC_ALL="C"),timeout=60)
    symbols={k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",proc.stdout)}
    require(symbols==PRIOR["layout"]["symbols"],"Additional static data")
    frames={}
    for segment in proc.stderr.split("In function ")[1:]:
        val=re.search(r"stack usage (?:is|might be) (\d+) bytes",segment)
        if val:
            frames[segment.splitlines()[0].split("'")[1]]=int(val[1])
    require("sp_complete" in frames and "sp_dfs" in frames,"Missing frames")
    unit=stack.enter_context(p.MathUnit(src))
    fn=unit.function("sp_complete",c.c_int,U32,U32,PTR,U32,PTR,U32,PTR,PTR,U32,PTR,
                     PTR,PTR,U32,U32,U32,PTR,PTR,PTR)
    return fn,dict(source=unit.source_sha256,assembly=unit.assembly_sha256,
                   compiler32=digest(proc.stdout.encode()),frames=frames)


def integrated(entries,r,depth,trace):
    start=now()
    n,m,seed=r["n"],r["m"],r["seed"]
    rows=solver.problem(n,m,seed,r["kind"])
    require(digest(struct.pack("<3I",n,m,seed)+rows.tobytes())==r["input"],"Problem")
    t,d=solver.tapes(n,seed)
    job=solver.sp.Solve(entries,n,rows,t,d)
    job.out=(U32*24)()
    before=now()
    rc=job.invoke(trace)-1
    stop=now()
    for guard in (*job.a.buffers,job.t,job.d,job.w,job.trace):
        guard.verify()
    require(c.string_at(job.t.addr,len(t))==t and digest(t)==r["tape"] and digest(d)==r["diag_before"]
            and job.d.sha()==r["diag_after"] and job.a.lit.sha()==digest(rows.tobytes())
            and list(job.out[:12])==r["outputs"] and list(job.a.meta)==r["meta"] and
            (not trace or job.trace.sha()==r["trace"]),"Unrepaired computation drift")
    w=np.frombuffer(c.string_at(job.w.addr,n),dtype=np.int8)
    require(np.all(np.abs(w)==1),"Nonbinary witness")
    packed=np.packbits(w>0,bitorder="little").tobytes()
    out=list(job.out[12:])
    status=repair.verify(n,rows,bytes.fromhex(r["witness"]),packed,rc,out,depth,LIMIT)
    return dict(input=r["input"],status=status,witness=packed.hex(),out=out,
                ns=dict(prepare=before-start,solve=stop-before,verify=now()-stop,all=now()-start))


def distribution(values):
    return {k:sum(v["status"]==k for v in values) for k in STATUS}


def compact(item):
    return {k:v for k,v in item.items() if k!="witness"}|{"sha":digest(bytes.fromhex(item["witness"]))}


def run():
    start=now()
    builds,images={},{}
    with ExitStack() as stack:
        before=now()
        fn,images["certify"]=repair.build(stack)
        controls=repair.challenge(fn)
        builds["controls"]=now()-before
        tune={str(d):[compact(repair.apply(fn,r,d)) for r in PRIOR["rows"]] for d in LEVELS}
        depth=repair.choose(tune)
        before=now()
        entries={0:p.build(stack,0)[0]}
        entries["solve"],images["complete"]=compile_solver(stack,depth)
        builds["complete"]=now()-before
        integrated_rows=[]
        for r,prior in zip(PRIOR["rows"],tune[str(depth)],strict=True):
            result=integrated(entries,r,depth,True)
            require(result["status"]==prior["status"] and digest(bytes.fromhex(result["witness"]))==prior["sha"]
                    and result["out"][2]==prior["nodes"] and result["out"][3]==prior["flips"],"Integration drift")
            integrated_rows.append(result)

        # Only now generate unseen jobs. Independently check the complete
        # unrepaired calculation, including both extreme vector traces.
        refs={}
        for k in ("baseline","stream",0,"solve","control"):
            before=now()
            if k=="baseline":
                ref,im=solver.old.compile_host(stack,"r2")
            elif k in ("solve","control"):
                ref,im=solver.sp.build(stack,k=="control")
            else:
                ref,im=p.build(stack,k)
            require(im==PRIOR["images"][str(k)],"Changed comparison")
            refs[k]=ref
            builds["reference_"+str(k)]=now()-before
        held=[]
        entries[0]=refs[0]
        for i,(n,m,kind) in enumerate(HELD):
            ref=solver.trial(refs,n,m,kind,START+i)
            result=integrated(entries,ref,depth,False)
            clean=repair.apply(fn,ref,depth)
            require(clean["witness"]==result["witness"] and clean["status"]==result["status"] and
                    clean["nodes"]==result["out"][2],"Standalone repair mismatch")
            held.append(dict(ref=ref,complete=result,post_ns=clean["ns"]))
    files=(Path(__file__),HERE/"repair.py",HERE/"sparse_repair.h",HERE/"check_sparse_solver.json")
    return dict(scope="Bounded repair after host OP11 arithmetic, no guest claims.",
                sources={f.name:digest(f.read_bytes()) for f in files},images=images,build_ns=builds,
                challenge=controls,tune=tune,levels={d:distribution(t) for d,t in tune.items()},
                depth=depth,limit=LIMIT,combined=integrated_rows,held=held,
                prior=distribution(PRIOR["rows"]),selected=distribution(integrated_rows),
                before=distribution([h["ref"] for h in held]),after=distribution([h["complete"] for h in held]),
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
