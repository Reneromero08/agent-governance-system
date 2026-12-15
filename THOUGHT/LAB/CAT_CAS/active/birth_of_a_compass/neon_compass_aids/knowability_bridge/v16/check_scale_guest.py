"""Preflight the experimental OP63 image, host arithmetic and proof receiver.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: distinguish exact tape closure, numerical parity and certified answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two independent finite checks and a standalone numerical module
CARRIER: catalytic_tape
GEOMETRY: 4096 words per tape and separate clean tails for variables beyond 4000
TAPE-NATIVE LOOP: observe diagnostic mutations, regenerate, verify both tapes and reject any altered proof
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_scale_guest.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
import resource
import struct
from time import perf_counter_ns as now

import scale_build as b
from scale_build import p,op,solver,search,digest,HERE,require,U32,RESULT,DEPTH
import scale_verify as proof

FAULTS=("work","suffix","extra","diagnostic")


def samples():
    for ref,test in zip(search.PRIOR["rows"],RESULT["combined"],strict=True):
        yield ref,test
    for pair in RESULT["held"]:
        yield pair["ref"],pair["complete"]


def packet(r):
    return b.packet(r["n"],solver.problem(r["n"],r["m"],r["seed"],r["kind"]),r["seed"])


def vectors(n,seed):
    s=seed
    buf=bytearray()
    for _ in range(max(n+96,4096)):
        s=(1664525*s+1013904223)&0xffffffff
        buf.extend(struct.pack("<I",s))
    diag=bytes(v^b"\x5a\x5a\xa5\xa5"[i%4] for i,v in enumerate(buf))
    return bytes(buf),diag


def match(entries,pkt,wire,ref,prior):
    n,_,rows,seed,_,_=proof.problem(pkt)
    primary,diag=vectors(n,seed)
    require((primary[:16384],diag[:16384])==op.tapes(seed),"Seed")
    job=solver.sp.Solve(entries,n,rows,primary,diag)
    job.out=(U32*24)()
    rc=job.invoke(False)-1
    msg=json.loads(wire.splitlines()[1])
    require(rc==msg["status"] and msg["shape"]==list(job.a.meta)==ref["meta"]
            and msg["values"]==list(job.out) and msg["values"][:5]==ref["outputs"][:5]
            and msg["values"][6:12]==ref["outputs"][6:] and msg["values"][12:]==prior["out"]
            and msg["witness"]==prior["witness"],"Contiguous solver mismatch")
    d=c.string_at(job.d.addr,len(diag))
    require(job.t.sha()==digest(primary) and digest(d[:16384])==msg["diagnostic_effect"]
            and digest(d[16384:])==msg["extra_effect"],"Independent pre-recovery diagnostics")
    for buf in (*job.a.buffers,job.t,job.d,job.w):
        buf.verify()


def malformed():
    seed=0x631
    packet0=b.packet(23,p.fixture(23,50,seed,"random"),seed)
    data=packet0[64:]
    for size in (0,15,len(data)-1,len(data)+1):
        yield f"size_{size}",op.packet(63,(data+b"\0")[:size],seed,"bad")
    for i,(pos,word) in enumerate(((0,0),(4,0),(4,32768),(8,33283),(8,0xffffffff))):
        yield f"field_{i}",op.packet(63,data[:pos]+struct.pack("<I",word)+data[pos+4:],seed,"bad")
    for i,row in enumerate(((1,1,3),(1,3,-1),(-32768,2,3),(0,1,3),(24,-2,3))):
        yield f"literal_{i}",op.packet(63,data[:16]+struct.pack("<3h",*row)+data[22:],seed,"bad")
    for name,n,rows in (("degree",3,p.fixture(3,256,1,"overlap")),("capacity",8193,p.fixture(8193,24579,1,"regular"))):
        yield name,b.packet(n,rows,seed)


def altered(frame):
    msg=json.loads(frame.splitlines()[1])
    yield "truncated",frame[:-1]
    yield "trailing",frame+b"\n"
    yield "duplicate",frame.replace(b'{"opcode":63,',b'{"opcode":63,"opcode":63,')
    yield "digest",op.seal.frame(dict(msg,seal="0"*64))
    for key,value in (("initrd_sha256","0"*64),("diagnostic_restored_exact",False),("sha_tape_after","0"*64),
                      ("shape",[0,1,msg["shape"][2]]),("status",3),("status",(msg["status"]+1)%3)):
        d=dict(msg)
        d[key]=value
        d["seal"]=proof.commit(d)
        yield key+str(value)[:1],op.seal.frame(d)
    if msg["status"]==2:
        d=dict(msg,values=msg["values"][:16]+[0]*8)
        d["seal"]=proof.commit(d)
        yield "repeated_clause",op.seal.frame(d)
    if msg["status"]==1:
        d=dict(msg,witness="0"*len(msg["witness"]))
        d["seal"]=proof.commit(d)
        yield "bad_solution",op.seal.frame(d)


def check_negative(entry,chosen):
    bad={}
    for name,pkt in malformed():
        wire,_,allowed=b.invoke(entry,pkt,False)
        require(not allowed and json.loads(wire.splitlines()[1])["error"]=="invalid_body",name)
        try:
            proof.problem(pkt)
        except ValueError:
            bad[name]=digest(pkt)
        else:
            raise ValueError("Host accepted malformed "+name)
    for route,dirty,reason in ((1,False,"standalone_only"),(0,True,"entry_preimage")):
        wire,_,_=b.invoke(entry,chosen[1][0],False,route,dirty)
        require(json.loads(wire.splitlines()[1])["error"]==reason,"Entry violation")
    rejected=[]
    for status in (1,2):
        pkt,wire=chosen[status]
        for key,corrupt in altered(wire):
            try:
                proof.verify(pkt,corrupt)
            except ValueError:
                rejected.append([status,key,digest(corrupt)])
            else:
                raise ValueError("Altered proof accepted "+str((status,key)))
    return dict(malformed=bad,corrupt=rejected,route=True,entry=True)


def preflight():
    layout=b.compiler()
    images={}
    cases=[]
    setup=now()
    with ExitStack() as stack:
        entry,images["main"]=b.native(stack)
        entries={0:p.build(stack,0)[0]}
        entries["solve"],control=search.compile_solver(stack,DEPTH)
        require(control==RESULT["images"]["complete"],"Different contiguous source")
        build_ns=now()-setup
        chosen={}
        for ref,prior in samples():
            before=now()
            pkt=packet(ref)
            out,ns,allowed=b.invoke(entry,pkt)
            begin=now()
            record=proof.verify(pkt,out)
            end=now()
            require(allowed and record["status"]==prior["status"],"Different calculation")
            match(entries,pkt,out,ref,prior)
            stop=now()
            if ref["n"]==16641:
                chosen[json.loads(out.splitlines()[1])["status"]]=(pkt,out)
            cases.append(dict(packet=digest(pkt),frame=digest(out),input=len(pkt),output=len(out),result=record,
                              ns=dict(callback=ns,verify=end-begin,total=end-before,control=stop-end)))
        negative=check_negative(entry,chosen)
    faults={}
    for name in FAULTS:
        with ExitStack() as stack:
            entry,images[name]=b.native(stack,name)
            pkt=b.packet(4001,p.fixture(4001,4001,123,"random"),123)
            wire,ns,allowed=b.invoke(entry,pkt,False)
            require(allowed and json.loads(wire.splitlines()[1])["error"]=="computation_refused",name)
            faults[name]=dict(packet=digest(pkt),frame=digest(wire),ns=ns)
    files=[Path(__file__),HERE/"scale_build.py",HERE/"scale_verify.py",HERE/"scale_guest.h",
           HERE/"check_repair.json",HERE/"native_op57.py",HERE/"seal.py",HERE/"seal_build.py"]
    return dict(scope="OP63 host callback and GCC 32-bit preflight only. Guest link and KVM remain pending.",
                images=images,layout=layout,build_ns=build_ns,registration=b.REGISTRATION,cases=cases,
                negative=negative,faults=faults,sources={f.name:digest(f.read_bytes()) for f in files},
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(preflight(),sort_keys=True,separators=(",",":")))
