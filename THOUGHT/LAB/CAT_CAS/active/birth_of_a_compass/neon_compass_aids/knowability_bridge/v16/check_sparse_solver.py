"""Test the extended host solver end to end, preserving exact witness evidence.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify the original two power-vector searches, both cavity attempts and the selected assignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite readouts on signed triples
CARRIER: catalytic_tape
GEOMETRY: two extended host arrays with the original 96-word protected suffix held fixed
TAPE-NATIVE LOOP: uncompute on the primary, check both diagnostic calls and independently score every witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_sparse_solver.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import ctypes as c
import hashlib
import itertools
import json
from pathlib import Path
import resource
import struct
from time import perf_counter_ns as now

import sparse_solver as sp
from sparse_solver import p,HERE,digest,np,require
import native_phase as old

SEED=0x534f4c00
BASE=520*519//2
SMALL=((3,0,"random"),(13,46,"cube"),(24,24,"regular"),(71,260,"random"),
       (96,192,"regular"),(337,611,"random"),(519,519,"regular"),(520,3200,"random"))
FRESH=((4000,4000,"random"),(4001,4001,"random"),(8193,8193,"regular"),
       (16641,16641,"regular"),(16641,16641,"random"),(16641,33282,"regular"),
       (16641,16641,"cube"),(32766,32766,"regular"))


def problem(n,m,seed,kind):
    if kind!="cube":
        return p.fixture(n,m,seed,kind)
    rows=p.fixture(n,m,seed,"random")
    # Include all sign choices of the same three variables.
    rows[:8]=np.array(list(itertools.product((-1,1),repeat=3)))*np.array([1,2,3])
    return rows


def tapes(n,seed):
    first,second=old.op.tapes(seed)
    extra=max(0,n-4000)*4
    a,b=(hashlib.shake_256(key+struct.pack("<I",seed)).digest(extra) for key in (b"tail-a",b"tail-b"))
    return first+a,second+b


def recount(n,rows,packed):
    require(len(packed)==(n+7)//8 and (n%8==0 or packed[-1]>>(n%8)==0),"Witness padding")
    def satisfied(lit):
        pos=abs(lit)-1
        return ((packed[pos//8]>>(pos%8))&1)==(lit>0)
    return sum(not any(satisfied(z) for z in t) for t in struct.iter_unpack("<3h",rows.tobytes()))


def baseline(fn,seed,rows,n,w,diagnostic,out):
    body=struct.pack("<6I",n,len(rows),16,16,12,0)+rows.tobytes()
    pkt=old.op.packet(11,body,seed,"sp"+str(seed))
    job=old.Job(pkt)
    (wire,primary,diag),ns=job.invoke(fn)
    msg=json.loads(wire.splitlines()[1])
    expected="".join("1" if k==1 else "0" for k in w)
    keys=("k2_u1_raw_unsat","k2_u2_raw_unsat","k2_raw_unsat","after_bethe_unsat","final_unsat",
          "corrupt_tape_unsat","nk_skip_uncompute_detected")
    require(msg["witness"]==expected and msg["n_vars"]==n and msg["m_clauses"]==len(rows)
            and msg["k2_iters"]==12 and primary==job.primary and diag==diagnostic
            and msg["nk_corrupt_detected"] is bool(out[5]) and all(msg[k]==out[i] for i,k in enumerate(keys)),
            "Disagrees with complete legacy callback")
    return dict(packet=digest(pkt),reply=digest(wire),ns=ns)


def trial(entries,n,m,kind,seed):
    begin=now()
    rows=problem(n,m,seed,kind)
    t,d=tapes(n,seed)
    raw=rows.tobytes()
    desc=digest(struct.pack("<3I",n,m,seed)+raw)
    ready=now()
    job=sp.Solve(entries,n,rows,t,d)
    start=now()
    require(job.invoke(False)==1,"Release call")
    end=now()
    w,diag=job.result()
    packed=np.packbits(w>0,bitorder="little").tobytes()
    out=list(job.out)
    u=recount(n,rows,packed)
    require(u==out[4] and (kind!="cube" or u>0),"Wrong public score")
    conclusion="SAT" if u==0 else "UNKNOWN"
    checked=now()
    reference=baseline(entries["baseline"],seed,rows,n,w,diag,out) if n<=520 else None
    before_trace=now()
    # Reuse the exact same workspaces, including consumed cells and solver
    # data. Reset the deliberately mutated diagnostic before tracing.
    c.memmove(job.d.addr,d,len(d))
    require(job.invoke(True)==1,"Instrumented call")
    result=job.result()
    require(result[0].tobytes()==w.tobytes() and result[1]==diag and list(job.out)==out,"Trace effect")
    traced=now()
    oracle=p.Oracle(entries["stream"],n,rows)
    for _ in range(12):
        oracle.step()
    vectors=job.check(entries,oracle,result)
    independent=now()
    # Change the complete starting contents, including the protected suffix.
    # Deliberate corruption depends on the diagnostic preimage.
    salt=struct.pack("<I",seed)
    a,b=(hashlib.shake_256(tag+salt).digest(len(t)) for tag in (b"new-a",b"new-b"))
    job.tape,job.kill=a,b
    c.memmove(job.t.addr,a,len(a))
    c.memmove(job.d.addr,b,len(b))
    require(job.invoke(False)==1,"Arbitrary tape call")
    other=job.result()
    require(np.array_equal(other[0],w) and list(job.out[:5])==out[:5] and list(job.out[6:])==out[6:],
            "Numerical dependence on tape")
    stop=now()
    return dict(n=n,m=m,kind=kind,seed=seed,input=desc,dimension=n*(n-1)//2,meta=list(job.a.meta),
                status=conclusion,score=u,witness=packed.hex(),outputs=out,vectors=vectors,
                trace=job.trace.sha(),tape=digest(t),diag_before=digest(d),diag_after=digest(diag),
                other=[digest(a),digest(b),digest(other[1]),job.out[5]],reference=reference,
                buffers=job.accounting(),oracle_arrays=oracle.allocated(),
                ns=dict(generate=ready-begin,allocate= start-ready,solve=end-start,receiver=checked-end,
                        legacy=before_trace-checked,traced=traced-before_trace,oracle=independent-traced,
                        arbitrary=stop-independent,all=stop-begin))


def controls(entries):
    n,m=4001,4001
    seed=SEED+70
    t,d=tapes(n,seed)
    rows=problem(n,m,seed,"random")
    test=sp.Solve(entries,n,rows,t,d)
    answers=[]
    for i in range(4):
        if i==0:
            answer=test.invoke(False,length=test.length-1)
        elif i==1:
            test.bp=257
            answer=test.invoke(False)
            test.bp=16
        elif i==2:
            test.bethe=257
            answer=test.invoke(False)
            test.bethe=16
        else:
            test.a.cap-=1
            answer=test.invoke(False)
        require(answer==(-5 if i==3 else -20) and test.t.sha()==digest(t) and test.d.sha()==digest(d),
                "Refusal altered tape")
        answers.append(answer)
    # Mutating the packed returned witness must not certify a false SAT.
    bad=bytes((n+7)//8)
    require(recount(n,rows,bad)>0,"Tampered assignment")
    try:
        recount(n,rows,bad[:-1]+b"\x80")
    except ValueError as er:
        require(str(er)=="Witness padding","Wrong refusal")
    else:
        raise ValueError("Noncanonical padding")
    return dict(refusals=answers,all_negative=recount(n,rows,bad),padding=True)


def summary(rows,layout):
    large=[]
    for r in rows:
        if r["dimension"]<BASE*1000:
            continue
        b=r["buffers"]
        clean=layout["static"]+sum(b[k] for k in ("input","pivots","terms","cells","meta","report","witness"))
        ns=r["ns"]
        large.append(dict(n=r["n"],m=r["m"],kind=r["kind"],variables=r["n"]/520,
                          pair_factor=r["dimension"]/BASE,status=r["status"],score=r["score"],
                          solver_bytes=clean,tapes=b["primary"]+b["diagnostic"],trace=b["trace"],
                          solve_ns=ns["solve"],receipt_ns=sum(ns[k] for k in ("generate","allocate","solve","receiver")),
                          extra_check_ns=ns["oracle"]+ns["traced"],all_ns=ns["all"]))
    return dict(jobs=len(rows),comparisons=sum(r["reference"] is not None for r in rows),
                sat=sum(r["status"]=="SAT" for r in rows),unknown=sum(r["status"]=="UNKNOWN" for r in rows),
                large=large,trace_values=sum(r["n"] for r in rows)*48)


def run():
    begin=now()
    layout=sp.layout()
    with ExitStack() as stack:
        entries,images,build={},{},{}
        for key in ("baseline","stream",0,"solve","control"):
            t=now()
            if key=="baseline":
                fn,im=old.compile_host(stack,"r2")
            elif key in ("solve","control"):
                fn,im=sp.build(stack,key=="control")
            else:
                fn,im=p.build(stack,key)
            entries[key]=fn
            images[str(key)]=im
            build[str(key)]=now()-t
        rejected=controls(entries)
        trials=[trial(entries,n,m,k,SEED+i) for i,(n,m,k) in enumerate(SMALL+FRESH)]
    pins=(Path(__file__),HERE/"sparse_solver.h",HERE/"sparse_solver.py",HERE/"check_power.json",
          HERE/"native_phase.py",HERE/"check_phase.json")
    return dict(scope="Host OP11 arithmetic on enlarged buffers. No guest or registry change.",
                sources={f.name:digest(f.read_bytes()) for f in pins},images=images,layout=layout,
                controls=rejected,build_ns=build,rows=trials,summary=summary(trials,layout),
                elapsed_ns=now()-begin,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
