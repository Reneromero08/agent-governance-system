"""Use both vacant array suffixes for unsigned byte accesses within CmStorage.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure whether packed OP63 instructions can safely cross the array boundary
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/span24.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import ctypes as c
import re

import uniform_bench as bench
from uniform_bench import u,f,b,d,tune,require,digest,HERE
from uniform24 import replace,U32,PTR,p


def extend(src):
    start="static inline int u24_room("
    end="static inline uint32_t u24_load("
    helpers=(HERE/"span24.h").read_text()
    src=replace(src,d.section(src,start,end),helpers+"\n")
    src=replace(src,"uint32_t u24_load(unsigned pc,unsigned mag)",
                "uint32_t u24_load(const unsigned char *base,unsigned pc,unsigned mag)")
    src=replace(src,"    const uint8_t *p=(const uint8_t *)CM.high.y+3U*pc;",
                "    const unsigned char *p=base+3U*pc;")
    src=replace(src,"int u24_put(unsigned pc,","int u24_put(unsigned char *base,unsigned capacity,unsigned pc,")
    src=replace(src,"pc>=4U*CM_U/3U","3U*(pc+1U)>capacity")
    src=replace(src,"    uint8_t *p=(uint8_t *)CM.high.y+3U*pc;",
                "    unsigned char *p=base+3U*pc;")
    src=replace(src,"    uint32_t symmetry=0,program=DU_TAG;", """    uint32_t symmetry=0,program=DU_TAG;
    unsigned count=CM.occupied;
    if (count>CM_U) return -1;
    unsigned char *base=span_start(count);
    unsigned capacity=4U*(2U*CM_U-count);""")
    src=replace(src,"unsigned start=(3U*pc+3U)/4U,end=start;","unsigned start=span_row(count,pc),end=start;")
    src=replace(src,"if (!u24_room(pc,other))","if (!span_room(count,pc,other))")
    src=replace(src,"!u24_room(limit,ordinary)","!span_room(CM.occupied,limit,ordinary)")
    src=replace(src,"    uint8_t *out=(uint8_t *)CM.high.y+3U*limit;",
                "    unsigned char *base=span_start(CM.occupied);\n    uint8_t *out=base+3U*limit;")
    require(src.count("u24_put(pc++")==2 and src.count("u24_load(pc++")==2,"Instruction accesses")
    src=src.replace("u24_put(pc++","u24_put(base,capacity,pc++").replace("u24_load(pc++","u24_load(base,pc++")
    return replace(src,"du_term(u24_load(k-1U,mag))","du_term(u24_load(base,k-1U,mag))")


def core():
    return extend(u.core(bench.choice()[0]))


def compiler():
    asm,reg=d.assembly(core())
    require(reg["symbols"]==f.TEST["layout"]["registry"]["symbols"] and
            "s63_leaf:" in asm and "cm_memory" in asm and "s63_leaf" in reg["frames"] and
            max(reg["frames"].values())<65536 and
            not re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",asm),"Compiler contract")
    return dict(registry=reg,legacy=digest(d.legacy().encode()),pointer=4,static_delta=0)


class Native(d.Native):
    def __init__(self,stack,config=d.DEFAULT,addr=None,probe="",policy=f.DEFAULT,eager=None,change=None):
        if eager is None:
            eager=bench.choice()[0]
        code=extend(u.pack(f.source(policy,config,None,probe,f.WIDTH),eager))
        if change:
            code=change(code)
        code+="\nunsigned u24_mag(void) { return CM.hint[2]; }\n"
        self.guard=None
        if addr is None:
            self.guard=p.Guard(d.POOL)
            addr=self.guard.addr
        self.unit=unit=stack.enter_context(p.MathUnit(code))
        size=unit.function("cm_attach",U32,PTR)(addr)
        require(addr and addr%8==0 and size==f.TEST["alternating"]["images"]["main"]["bytes"],"Native storage")
        self.image=dict(source=unit.source_sha256,assembly=unit.assembly_sha256,bytes=size)
        self.count=unit.function("cm_count",U32,U32)
        self.path=unit.function("du_path",U32)
        self.reason=unit.function("du_reason",U32)
        self.mag=unit.function("u24_mag",U32)
        self.entry=(unit.function("host_scale",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR,U32),
                    unit.function("v11_external_route_ok",c.c_int,U32,PTR,U32))


def schedule(engine):
    kind,mag=engine.reason(),engine.mag()
    count,pc,ordinary,pairs,single=engine.stats()
    require(kind in range(6) and engine.path()==int(kind==1) and mag<=85 and (kind==1 or not mag),"Plan")
    if kind==1:
        require(2*pairs+ordinary==count and pairs+single==pc and count<=1099846 and
                (3*pc+2*ordinary<=4*(2199692-count) if mag else 4*pc+2*ordinary<=4399384),"Capacity")
    return [kind,mag,count,pc,ordinary,pairs,single]


if __name__=="__main__":
    print("PASS i386 compiler",compiler()["registry"]["source"])
