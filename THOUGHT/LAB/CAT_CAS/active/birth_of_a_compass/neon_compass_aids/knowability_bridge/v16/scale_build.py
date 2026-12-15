"""Prepare an external S631 solver leaf with separate static high tails.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: leave the original physical geometry and packet dispatcher intact for other operations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone witness
CARRIER: catalytic_tape
GEOMETRY: 4000 working words, protected suffix and two charged 28767-word solver arrays
TAPE-NATIVE LOOP: solve, verify the primary, capture diagnostic effects, recover and verify both tapes
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_scale_guest.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for native preflight
"""

import ctypes as c
import hashlib
import json
import os
import re
import struct
import subprocess
from time import perf_counter_ns as now

import check_repair as search
from check_repair import p,HERE,solver,require,digest,U32,PTR
import native_op57 as op
import seal_build as build
from seal_build import pin,replace,CONTROL

RESULT=json.loads((HERE/"check_repair.json").read_bytes())
DEPTH=RESULT["depth"]
REGISTRATION=dict(op=63,name="S631_SPARSE_K2",lo=0,hi=3999,sc=4000,br=0,bw=0,cp=0)
EXTRA=r"""
static volatile uint32_t s63_extra[2][28767];
#define S63_AT(t,i) (*((i)<4000U ? ((t)+(i)) : (s63_extra[(t)==(volatile uint32_t *)HOLO_V11_TAPE_ADDR?0:1]+((i)-4000U))))
"""
HOST=r"""
int host_scale(volatile uint32_t *t,volatile uint32_t *d,const uint8_t *pkt,uint32_t n,const uint8_t *bind,
               uint8_t *out,uint32_t limit,uint32_t *commits,uint32_t pipeline) {
    if (n<64) return -1;
    primary=t; diagnostic=d; sink=out; cap=limit; pos=completed=overrun=0; routed=pipeline;
    s63_leaf(t,d,pkt+64,n-64,bind,bind+32,pkt+24,n,bind+64);
    *commits=completed;
    return overrun?-1:(int)pos;
}
"""


def body(fault=None):
    src=search.code(DEPTH)
    require(digest(src.encode())==RESULT["images"]["complete"]["source"] and
            src.count("tape[SP_AT(i)]")==10,"Solver drift")
    src=replace(src,"#define SP_AT(i) ((i)<4000U?(i):(i)+96U)",EXTRA)
    src=replace(src,"kill[SP_AT(i)]","S63_AT(kill,i)").replace("tape[SP_AT(i)]","S63_AT(tape,i)")
    require("SP_AT" not in src,"Unmapped array")
    src+="\n"+(HERE/"scale_guest.h").read_text()
    if fault is not None:
        marker="    if (rc<1 || rc>3 || !s63_state(t,d,n,seed,1))"
        change={"work":"t[187]^=1U;","suffix":"t[4001]^=1U;","extra":"s63_extra[0][0]^=1U;",
                "diagnostic":"d[4095]^=1U;"}[fault]
        src=replace(src,marker,"    "+change+"\n"+marker)
    return src


def core():
    text=pin(build.D/build.CORE,CONTROL["full_source_sha256"][build.CORE])
    a=text.index("__attribute__((weak)) void v11_register_external_modules(")
    z=text.index("static void v11_init_all_modules(",a)
    text=text[:a]+text[z:]
    marker="    const HoloModuleDesc *leaf = v11_find_module(hdr.opcode);"
    check=r"""    if (hdr.opcode==63U && (hdr.flags!=1U || hdr.payload_bytes<16U || c_rd_u32(pay+12)!=hdr.tape_seed)) {
        v11_serial_puts("QEMU_JSON_BEGIN\n{\"tape_initialized\":false,\"error\":\"invalid_s631_header\"}\nQEMU_JSON_END\n");
        v11_outb(0xF4, 0x01); return;
    }
"""
    return replace(text,marker,check+marker)+"\n"+body()


def compiler():
    src=core()
    build.compile_unit(src)
    flags=[x for x in build.flags() if x!="-Werror"]
    proc=subprocess.run(["gcc","-pipe",*flags,"-Wstack-usage=1","-S","-o","-","-x","c","-"],input=src,
                        text=True,capture_output=True,check=True,cwd=HERE,env=dict(os.environ,LC_ALL="C"),timeout=90)
    asm=proc.stdout
    require("s63_leaf:" in asm and not re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",asm),"Freestanding")
    objects={k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",asm)}
    require(objects["s63_extra"]==2*4*28767 and objects["s63_terms"]==objects["s63_cells"]==18000000,
            "High water storage")
    frames={}
    for segment in proc.stderr.split("In function ")[1:]:
        val=re.search(r"stack usage (?:is|might be) (\d+) bytes",segment)
        if val:
            frames[segment.splitlines()[0].split("'")[1]]=int(val[1])
    require("s63_leaf" in frames and max(frames.values())<65536,"Missing frame")
    return dict(source=digest(src.encode()),assembly=digest(asm.encode()),symbols=objects,frames=frames,
                static=sum(objects.values()),extension=sum(v for k,v in objects.items() if not k.startswith("g_v11_")
                    and k not in ("g_payload_op","stage_commits")))


def native(stack,fault=None):
    src=op.math_services()+"\n#define S63_HOST\n"+body(fault)+HOST
    unit=stack.enter_context(p.MathUnit(src))
    fn=unit.function("host_scale",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR,U32)
    admit=unit.function("v11_external_route_ok",c.c_int,U32,PTR,U32)
    return (fn,admit),dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


def packet(n,rows,seed):
    return op.packet(63,struct.pack("<4sIII",b"S631",n,len(rows),seed)+rows.tobytes(),seed,"S631")


def invoke(entry,pkt,ok=True,route=0,bad_entry=False):
    fn,admit=entry
    seed=struct.unpack_from("<I",pkt,56)[0]
    primary,diag=op.tapes(seed)
    if bad_entry:
        primary=primary[:-1]+bytes([primary[-1]^1])
    data=p.Guard(len(pkt))
    t,d,out=(p.Guard(16384) for _ in range(3))
    for g,x in ((data,pkt),(t,primary),(d,diag)):
        c.memmove(g.addr,x,len(x))
    bind=b"".join(hashlib.sha256(x).digest() for x in (primary,pkt,b"abc"))
    commits=U32()
    start=now()
    allowed=admit(63,data.addr+64,len(pkt)-64)
    size=fn(t.addr,d.addr,data.addr,len(pkt),bind,out.addr,16384,c.byref(commits),route)
    ns=now()-start
    require(0<size<=16384 and commits.value==int(ok) and (allowed or not ok),"Leaf completion")
    for g in (data,t,d,out):
        g.verify()
    require(c.string_at(data.addr,len(pkt))==pkt and c.string_at(t.addr,16384)==primary
            and c.string_at(d.addr,16384)==diag,"Exact arrays")
    return c.string_at(out.addr,size),ns,allowed
