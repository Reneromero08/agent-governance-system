"""Synthesize a narrower plan only for uniform coefficient magnitudes.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_uniform24.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import ctypes as c
import re

import duplex_build as f
from duplex_build import d,b,require,replace,digest,HERE,U32,PTR,p

STORE=r"""                for (unsigned j=0;j<degree;++j) {
                    uint32_t item=CM.high.y[read++]|(j+1U==degree?CM_STOP:0U);
                    if (!u24_put(pc++,mag,item,&program)) return -1;
                }"""
SELECT=r"""        unsigned mag=u24_magnitude(n);
        /* Treat every lost crossed coordinate as two lost pairs.
         * This is a timing heuristic. Only exact counts admit a layout. */
        unsigned crossed=(terms/3U)*2U;
        unsigned internal=CM.head[n];
        unsigned lost=crossed+internal>CM.occupied?crossed+internal-CM.occupied:0U;
        unsigned estimate=crossed/2U>2U*lost?crossed/2U-2U*lost:0U;
        int tight=4U*terms+2U*CM.occupied>4U*CM_U+8U*estimate;
        if (mag && (U24_EAGER==1 || (U24_EAGER==2 && tight))) {
            used=u24_compile(n,terms,mag);
        } else {
            used=du_compile(n,terms);
            if (mag && (used==4 || used==5)) {
                du_reset();
                used=u24_compile(n,terms,mag);
            } else mag=0;
        }
        if (used==1) CM.answer.values[17]=mag;"""
ADVANCE=r"""
static int u24_advance(volatile uint32_t *t,unsigned k) {
    unsigned mag=CM.answer.values[17];
    if (mag>85U) return 0;
    return mag?u24_step(t,k,mag):du_step(t,k);
}
"""


def compact_compile(template):
    code=replace(template,"int du_compile(unsigned n,unsigned terms)","int u24_compile(unsigned n,unsigned terms,unsigned mag)")
    code=replace(code,"    uint32_t symmetry=0;","    uint32_t symmetry=0,program=DU_TAG;")
    code=replace(code,"        unsigned lo=CM.row[i],hi=CM.row[i+1U],end=pc;",
                 """        /* The scratch row begins on the next word boundary.
         * The shorter writes never touch a future, unread input word. */
        unsigned start=(3U*pc+3U)/4U,end=start;
        unsigned lo=CM.row[i],hi=CM.row[i+1U];""")
    code=replace(code,"(int)(end-pc)","(int)(end-start)")
    code=replace(code,"        unsigned read=pc;","        unsigned read=start;")
    code=replace(code,"                    CM.high.y[pc++]=op|DU_LEFT|CM_STOP;",
                 "                    if (!u24_put(pc++,mag,op|DU_LEFT|CM_STOP,&program)) return -1;")
    loop=d.section(code,"                for (unsigned j=0;j<degree;++j) CM.high.y[pc++]=","                ++other;")
    code=replace(code,loop,STORE+"\n")
    code=replace(code,"!du_room(pc,other)","!u24_room(pc,other)")
    code=replace(code,"    uint32_t program=DU_TAG,roles=DU_TAG,state=0,columns=DU_TAG;",
                 "    uint32_t roles=DU_TAG,state=0,columns=DU_TAG;")
    return replace(code,"    for (unsigned k=0;k<pc;++k) program=(program^CM.high.y[k])*DU_MUL;\n","")


def compact_step(template):
    text=replace(template,"int du_step(volatile uint32_t *t,unsigned iter)",
                 "int u24_step(volatile uint32_t *t,unsigned iter,unsigned mag)")
    text=replace(text,"!du_room(limit,ordinary)","!u24_room(limit,ordinary)")
    text=replace(text,"(uint8_t *)CM.high.y+4U*limit","(uint8_t *)CM.high.y+3U*limit")
    require(text.count("CM.high.y[pc++]")==2,"Forward words")
    text=text.replace("CM.high.y[pc++]","u24_load(pc++,mag)")
    return replace(text,"du_term(CM.high.y[k-1U])","du_term(u24_load(k-1U,mag))")


def pack(base,eager):
    require(eager in (0,1,2),"Packing policy")
    ctrl=d.section(base,"static int du_compile(","static int du_select(")
    part=d.section(base,"static int du_step(","/* Rebuild the canonical sorted columns")
    plan=f"#define U24_EAGER {eager}\n"+(HERE/"uniform24.h").read_text()+"\n"+compact_compile(ctrl)
    text=replace(base,ctrl,ctrl+plan)
    text=replace(text,"    CM.answer.values[18]=0;","    CM.answer.values[17]=0;\n    CM.answer.values[18]=0;")
    text=replace(text,"        used=du_compile(n,terms);",SELECT)
    text=replace(text,part,part+compact_step(part)+ADVANCE)
    text=replace(text,"fast?!du_step(t,k)","fast?!u24_advance(t,k)")
    text=replace(text,"CM.hint[1]=CM.answer.values[18];","CM.hint[1]=CM.answer.values[18]; CM.hint[2]=CM.answer.values[17];")
    if "du_selected(void)" in text:
        text=replace(text,"==DU_STAGE?du_step(t,k)","==DU_STAGE?u24_advance(t,k)")
        text+="\nunsigned u24_test_mag(void) { return CM.answer.values[17]; }\n"
    return text


def core(eager):
    return pack(f.core(),eager)


def compiler(eager):
    asm,reg=d.assembly(core(eager))
    require(reg["symbols"]==f.TEST["layout"]["registry"]["symbols"] and
            "s63_leaf:" in asm and "cm_memory" in asm and "s63_leaf" in reg["frames"] and
            max(reg["frames"].values())<65536 and
            not re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",asm),"Compiler contract")
    return dict(registry=reg,legacy=digest(d.legacy().encode()),pointer=4,static_delta=0)


def mutate(text,fault):
    marker="    if (fast<0) return -1;"
    changes={"source":"((uint8_t *)CM.high.y)[0]^=1U;",
             "sign":"((uint8_t *)CM.high.y)[2]^=32U;",
             "kind":"((uint8_t *)CM.high.y)[2]^=64U;",
             "end":"((uint8_t *)CM.high.y)[2]^=128U;",
             "scale":"CM.answer.values[17]--;",
             "too_large":"CM.answer.values[17]=86U;",
             "length":"CM.cut[0]=CM_D+1U;"}
    return replace(text,marker,marker+"\n    if (CM.answer.values[17]) { "+changes[fault]+" }")


class Native(d.Native):
    def __init__(self,stack,config=d.DEFAULT,fault=None,addr=None,probe="",policy=f.DEFAULT,eager=0,mutation=None):
        code=pack(f.source(policy,config,fault,probe,f.WIDTH),eager)
        if mutation:
            code=mutate(code,mutation)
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
