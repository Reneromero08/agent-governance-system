"""Regression and fault tests for the widened standalone solver.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: match the prior leaf and original legacy jobs and test wide refusal and restoration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/check_wide.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
"""

from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
import resource
import struct
from time import perf_counter_ns as now

import wide_confirm as study
from wide_confirm import w,proof,require,digest,HERE,read,triples,connected
from wide_build import replace,d,p,U32,PTR,op
from power_pairs import np
import run_span24 as old
import check_phase as phase
import check_scale_guest as scale

SEED=0x51644000
SAME=((3,0,"random"),(13,16,"cube"),(96,192,"regular"),(519,519,"regular"),(520,1040,"random"),
      (4000,4000,"random"),(4001,4001,"random"),(8193,8193,"regular"),(16641,33282,"regular"),
      (16641,16641,"cube"),(32766,32766,"regular"),(32767,32767,"random"))


def matched():
    for i,(n,m,mode) in enumerate(SAME):
        seed=SEED+i
        rows=w.b.solver.problem(n,m,seed,mode)
        yield w.b.packet(n,rows,seed),w.packet(n,rows.astype("<i4"),seed)


def extra():
    rows=np.array([[1,2,3],[1,4,5]],dtype="<i4")
    yield w.packet(8,rows,SEED)
    yield w.packet(524287,np.array([[1,-524287,2],[-1,524286,524285]],dtype="<i4"),SEED)
    yield w.packet(3,np.tile([[1,-2,3]],(16,1)).astype("<i4"),SEED)
    yield w.packet(65538,triples(65538,"high_cube",SEED),SEED)


def malformed():
    wide=w.packet(24,triples(24,"triple",SEED),SEED)
    data=wide[64:]
    for n in (0,15,len(data)-1,len(data)+1):
        yield "length"+str(n),op.packet(64,(data+b"0")[:n],SEED,"S641")
    for i,(pos,z) in enumerate(((0,0),(4,2),(4,524288),(8,524288),(8,0xffffffff))):
        yield "word"+str(i),op.packet(64,data[:pos]+struct.pack("<I",z)+data[pos+4:],SEED,"S641")
    for i,t in enumerate(((1,1,3),(1,-1,2),(0,1,-3),(-2147483648,1,3),(2147483647,3,4),(-25,3,4))):
        yield "literal"+str(i),op.packet(64,data[:16]+struct.pack("<3i",*t)+data[28:],SEED,"S641")
    yield "degree",w.packet(3,np.tile([[1,-2,3]],(17,1)).astype("<i4"),SEED)
    yield "terms",w.packet(524287,triples(524287,"beyond",SEED),SEED)


def reject(pkt,wire):
    try:
        proof.verify(pkt,wire)
    except ValueError:
        return
    raise ValueError("Unverified frame accepted")


def short_body(engine,pkt):
    # The ordinary benchmark wrapper requires a complete body header.
    # Exercise shorter packets directly at both native C entry points.
    first,second=op.tapes(SEED)
    data,t,dst,out=[p.Guard(z) for z in (len(pkt),16384,16384,4096)]
    for buf,value in ((data,pkt),(t,first),(dst,second)):
        c.memmove(buf.addr,value,len(value))
    commits=U32()
    require(64<=len(pkt)<80 and not engine.admit(64,data.addr+64,len(pkt)-64),"Short admission")
    size=engine.fn(t.addr,dst.addr,data.addr,len(pkt),bytes(96),out.addr,4096,c.byref(commits),0)
    require(0<size<=4096 and commits.value==0 and c.string_at(t.addr,16384)==first and
            c.string_at(dst.addr,16384)==second and c.string_at(data.addr,len(pkt))==pkt,"Short refusal")
    for buf in (data,t,dst,out,engine.guard):
        buf.verify()
    return c.string_at(out.addr,size),0,False,[]


def refusals(engine):
    invalid={}
    for label,pkt in malformed():
        raw,_,admitted,_=engine.invoke(pkt,False) if len(pkt)>=80 else short_body(engine,pkt)
        require(not admitted and json.loads(raw.splitlines()[1])["error"]=="invalid_body",label)
        try:
            proof.problem(pkt)
        except ValueError:
            invalid[label]=[digest(pkt),digest(raw)]
        else:
            raise ValueError("Bad host capacity "+label)
    pkt=next(extra())
    for route,stale,error in ((1,False,"standalone_only"),(0,True,"entry_preimage")):
        raw,_,_,_=engine.invoke(pkt,False,route,stale)
        require(json.loads(raw.splitlines()[1])["error"]==error,error)
    trials=read("wide_confirm")
    altered=[]
    for i in (0,3):
        msg=trials["rows"][i]["receipt"]
        pkt=w.packet(*study.formula(i))
        raw=op.seal.frame(msg)
        require(msg["status"]==(1 if i==0 else 2),"Expected certificates")
        reject(pkt,raw.replace(b'{"opcode":64,',b'{"opcode":64,"opcode":64,'))
        reject(pkt,raw[:-2])
        for key,value in (("shape",[0,2,0]),("status",3),("values",msg["values"][:13]+[99]+msg["values"][14:]),
                          ("initrd_sha256","0"*64),("tape_restored_exact",False),("diagnostic_restored_exact",False),
                          ("sha_tape_after","0"*64),("witness","00"*len(bytes.fromhex(msg["witness"])))):
            bad=dict(msg)
            bad[key]=value
            bad["seal"]=proof.prior.commit(bad)
            reject(pkt,op.seal.frame(bad))
            altered.append([i,key])
        if i==3:
            bad=dict(msg,values=msg["values"][:16]+[0]*8)
            bad["seal"]=proof.prior.commit(bad)
            reject(pkt,op.seal.frame(bad))
            altered.append([i,"duplicate clause"])
        else:
            # The final two bits are padding at n=524286.
            bits=bytearray.fromhex(msg["witness"])
            bits[-1]|=128
            bad=dict(msg,witness=bits.hex())
            bad["seal"]=proof.prior.commit(bad)
            reject(pkt,op.seal.frame(bad))
            altered.append([i,"padding"])
    return dict(invalid=invalid,route=True,preimage=True,altered=altered,framing=4)


def shared(stack,mode,expected):
    unit=stack.enter_context(p.MathUnit(w.legacy(True)))
    legacy=(unit.function("host_phase",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),
            unit.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32),unit.function("poison",None,U32))
    addr=unit.function("wide_base",PTR)()
    require(addr and addr%8==0,"Shared storage")
    c.memset(addr,0x7a,expected["sizes"][0])
    engine=w.Native(stack,mode,addr)
    previous=old.v.Native(stack)
    require(engine.image==expected and previous.image==old.pins(),"Shared images")
    tests=list(matched())+[(None,pkt) for pkt in extra()]
    cases=[]
    replies=[]
    for j,(job,ref) in enumerate(zip(phase.plan(),read("check_phase")["rows"],strict=True)):
        _,code,seed,body,bus,unseeded,hard=job
        other,pkt=tests[j] if j<len(tests) else tests[j%5]
        wire,now_ns,ok,_=engine.invoke(pkt)
        require(ok,"Wide admission")
        result=proof.verify(pkt,wire)
        if j<len(tests):
            rec=dict(packet=digest(pkt),frame=digest(wire),result=result,callback_ns=now_ns)
            if other is not None:
                a,ns,allowed=w.b.invoke(previous.entry,other)
                scale.proof.verify(other,a)
                x,y=[json.loads(r.splitlines()[1]) for r in (a,wire)]
                require(allowed and {key for key in x if x[key]!=y[key]}==
                        {"opcode","initrd_sha256","holo_json_sha256","seal"},"Numerical drift")
                rec.update(prior=digest(a),prior_ns=ns)
            cases.append(rec)
        else:
            require(digest(wire)==cases[j%5]["frame"],"Reused bank")
        q=op.packet(code,body,seed,"phase"+str(seed))
        ans,_=d.phase.Job(q,bus,unseeded).invoke(legacy)
        require([digest(r) for r in (q,*ans)]==[ref[k] for k in ("packet","reply","primary","diag")]
                and phase.verify(code,body,ans[0],hard)==ref["report"],"Legacy callback")
        replies.append([code,digest(q),digest(ans[0])])
    bad=[]
    for code,body in phase.bad_packets():
        require(not legacy[1](code,body,len(body)),"Legacy validation")
        bad.append([code,digest(body)])
    require(bad==read("check_phase")["malformed"],"Bad packets")
    return dict(legacy=dict(source=unit.source_sha256,assembly=unit.assembly_sha256),answers=cases,
                image=engine.image,interleaved=replies,legacy_invalid=len(bad))

FAULTS={
    "jump":("uint32_t seed_tag=w_jump_tag(),stamp=W_TAG;",
            "uint32_t seed_tag=w_jump_tag(),stamp=W_TAG; WP.jump[9][0]^=1U;"),
    "key":("        if (!w_step(lit,n,meta,k,t,&stamp)) return -2;",
           "        { if (k==4U) WI.key[0]^=1U<<19; if (!w_step(lit,n,meta,k,t,&stamp)) return -2; }"),
    "tail_key":("    if (!w_weights(n,meta[1],stamp))","    WI.key[0]^=1U<<19;\n    if (!w_weights(n,meta[1],stamp))"),
    "tag":("    if (!w_index(lit,n,m,meta,&stamp)) return -1;",
           "    if (!w_index(lit,n,m,meta,&stamp)) return -1;\n    stamp^=1U;"),
    "inverse":("            slots[v.dst[k-1U]]-=(uint32_t)x;",
               "            slots[v.dst[k-1U]]-=(uint32_t)x+1U;"),
    "delta":None,
    "stream":("    uint32_t tag=W_TAG,stamp=W_TAG;","    WP.bytes[0]^=1U;\n    uint32_t tag=W_TAG,stamp=W_TAG;"),
    "short":("    unsigned offset=0;","    saved->used=0;\n    unsigned offset=0;"),
    "spill":("    *state=w_spill_tag(stamp);\n    W_RECORD","    *state=w_spill_tag(stamp);\n    if (WP.spills) WP.spill[0]^=1;\n    W_RECORD"),
    "paired":None,
    "work":"t[34]^=1U;",
    "suffix":"t[4003]^=1U;",
    "diagnostic":"d[4094]^=1U;",
    "extra":"s63_extra[0][0]^=1U;",
    "recovery":None,
    "replay":None,
}


def change(src,k):
    if k=="paired":
        src=replace(src,"            slots[v.dst[k]]+=(uint32_t)x;","            slots[v.dst[k]]+=0U;")
        return replace(src,"            slots[v.dst[k-1U]]-=(uint32_t)x;","            slots[v.dst[k-1U]]-=0U;")
    if k=="recovery":
        return replace(src,"        if (mode==2 || mode==3 || (mode==0 && i>=4096U)) *y=expected;",
                       "        if (mode==2 || mode==3 || (mode==0 && i>=4096U)) *y=expected^(mode==2 && i==0);")
    if k=="replay":
        return replace(src,"!b.fit || a.tag!=b.tag","!b.fit || a.tag!=(b.tag^1U)")
    if k=="delta":
        return replace(src,"            if (slots[j]!=v.before[j] || v.check[j]!=delta[j])",
                       "            delta[j]^=1U;\n            if (slots[j]!=v.before[j] || v.check[j]!=delta[j])")
    value=FAULTS[k]
    if isinstance(value,str):
        tag="    if (rc<1 || rc>3 || !s63_state(t,d,n,seed,1))"
        return replace(src,tag,"    "+value+"\n"+tag)
    return replace(src,*value)


def faults(mode):
    records={}
    for name in FAULTS:
        with ExitStack() as st:
            pkt=list(extra())[0 if name!="extra" else 1]
            engine=w.Native(st,0 if name=="replay" else mode,fault=lambda s:change(s,name))
            wire,_,admit,_=engine.invoke(pkt,False)
            reason="restore_refused" if name=="recovery" else "computation_refused"
            require(admit and json.loads(wire.splitlines()[1])["error"]==reason,name)
            records[name]=dict(packet=digest(pkt),image=engine.image,refusal=digest(wire))
    return records


def compiler(mode):
    import re
    result=w.compiler()
    asm,reg=d.assembly(w.core(mode))
    require(reg["symbols"]==result["registry"]["symbols"] and "s63_leaf:" in asm and
            max(reg["frames"].values())<65536 and "s63_leaf" in reg["frames"] and
            not re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",asm),"32-bit selection")
    return dict(result,registry=reg)


def run():
    start=now()
    mode,expected=study.choice()
    layout=compiler(mode)
    # The native union containing int64_t is eight-byte aligned. i386
    # aligns it on a word and needs no pad after the low array.
    total,low,high,_,_,_,_,answer,_=expected["sizes"]
    require(layout["legacy"]["symbols"]["shared"]==low+high+answer and
            total==(low+7)//8*8+high+answer and low%8==4,"Architecture layout")
    d.b.build.compile_unit(w.source("wide_arena.h")+f"""
_Static_assert(__builtin_offsetof(WideMemory,high)=={low}U,"i386 alignment");
_Static_assert(__builtin_offsetof(WideMemory,answer)=={low+high}U,"i386 answer");
_Static_assert(sizeof(WideMemory)=={low+high+answer}U,"i386 pool");
""")
    with ExitStack() as stack:
        rec=shared(stack,mode,expected)
        checks=refusals(w.Native(stack,mode))
        helper=w.Native(stack,mode,fault=lambda s:s+"\n"+w.source("wide_limits.h"))
        require(helper.unit.function("w_limits",c.c_int)()==262145,"Codec limits")
        helper.guard.verify()
        codec=helper.image
    errors=faults(mode)
    files=(Path(__file__),*(HERE/k for k in ("wide_confirm.json","wide_limits.h","run_span24.py",
               "check_phase.json","check_scale_guest.py","wide_search.json")))
    return dict(scope="S641 native arithmetic and freestanding i386 preflight only.",
                layout=layout,shared=rec,refusals=checks,codec=codec,errors=errors,
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={k.name:digest(k.read_bytes()) for k in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
