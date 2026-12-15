"""Generate a sharing pair of translation units for the S631 experiment.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve the complete OP63 witness with no new static scratch bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_compact.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import ctypes as c
import json
import os
import re
import subprocess

import scale_build as b
from scale_build import p,op,HERE,require,replace,digest,U32,PTR
import native_phase as phase
from phase_build import section

POOL=9715680
METHOD="offsets"
DEFAULT=(2,0,1,1,2)
PRIOR=json.loads((HERE/"check_scale_guest.json").read_bytes())
OLD=json.loads((HERE/"phase_preflight.json").read_bytes())["layouts"][METHOD]
DECL=r"""
typedef union { V16Phases legacy; CmStorage compact; } V16Pool;
static V16Pool shared;
_Static_assert(sizeof(shared)==9715680U,"Shared bank grew");
#define v16_store (shared.legacy)
"""
HOST=r"""
static CmStorage *cm_memory;
unsigned cm_attach(void *p) { cm_memory=p; return sizeof(CmStorage); }
unsigned cm_count(unsigned k) {
    const unsigned v[]={CM.occupied,CM.cut[0],CM.cut[1],CM.cached[0],CM.cached[1]};
    return k<5?v[k]:UINT32_MAX;
}
"""
EDGES=r"""            for (uint32_t i=0;i<n;++i) {
                for (uint32_t k=CM.row[i];k<CM.row[i+1U];++k) {
                    uint32_t j=cm_col(k);
                    int32_t w=(int32_t)CM.key[k]>>16;
                    sp_sum[i]+=(int64_t)w*u[j];
                    sp_sum[j]+=(int64_t)w*u[i];
                }
            }
"""
ALIASES=r"""
#define sp_u (CM.high.solve.extreme)
#define sp_inv (CM.high.solve.inv)
#define sp_nu (CM.high.solve.nu)
#define sp_sum (CM.high.solve.sum)
#define s63_witness (CM.high.solve.witness)
#define s63_work (CM.head)
#define s63_lit (CM.lit)
#define s63_answer (CM.answer)
#define S63_MAX_M CM_M
#define S63_CAP CM_D
#define S63_WORDS (CM_N+1U)
"""


def arena():
    return (HERE/"compact_arena.h").read_text()+"\n"


def legacy(host=False):
    base=(phase.source if host else phase.b.source)(METHOD)
    decl="void *cm_base(void) { return &shared.compact; }" if host else "CmStorage *const cm_memory=&shared.compact;"
    return replace(base,"static V16Phases v16_store;",arena()+DECL+decl+"\n")


def body(config=DEFAULT,host=False,fault=None):
    banks,linear,prune,replay,hint=config
    require(banks in (0,1,2) and linear in (0,4,8,16,32) and prune in (0,1)
            and replay in (0,1) and hint in (0,1,2),"Plan")
    require(b.DEPTH==8,"Search budget")
    src=b.body(fault)
    get=lambda a,z:section(src,a,z)
    base=src[:src.index("/* OP11 stage A, restricted")]+arena()
    base+="#define CM (*cm_memory)\n"
    base+=HOST if host else "extern CmStorage *const cm_memory;\n"
    base+=f"#define CM_BANKS {banks}U\n#define CM_LINEAR {linear}U\n#define CM_PRUNE {prune}U\n#define CM_REPLAY {replay}U\n#define CM_HINT {hint}U\n"
    base+=get("#define PP_LIMIT","typedef struct { uint32_t dst,src;")
    base+=get("static unsigned pp_id(","static void pp_sift(")
    base+=get("static unsigned pp_abs(","static void pp_edge(")
    base+=(HERE/"compact_power.h").read_text()+"\n"
    part=get("#define K2_MAX_N 32767U","/* OP11 stages B and C")
    part=replace(part,"static volatile uint32_t s63_extra[2][28767];","#define s63_extra (CM.extra)")
    names="v s bc soft base u H Hprior Hreinf h3 hard best".split()
    aliases="".join(f"#define g_cav_{k} (CM.high.solve.{k})\n" for k in names)
    part=replace(part,get("static int16_t  g_cav_v[","static inline uint32_t mag_to_theta_q32("),aliases)
    base+=replace(part,"static uint32_t g_cav_ntemps = 4U;","#define g_cav_ntemps 4U")+ALIASES
    base+=get("static uint32_t sp_advance(","static int sp_weights(")
    part=get("static int sp_extremes(","static void sp_cavity(")
    part=replace(part,"sp_extremes(uint32_t n,uint32_t m,PowerCell *cells,uint32_t count,",
                 "cm_extremes(uint32_t n,uint32_t m,")
    loop=section(part,"            for (uint32_t k=0;k<count;++k) {","            uint64_t norm2=0,u2=0;")
    base+=replace(part,loop,EDGES)
    base+=get("static void sp_cavity(","int sp_solve(")
    base+=get("/* Optional certification after","int sp_complete(")
    base+=(HERE/"compact_solver.h").read_text()+"\n"
    base+=get("#ifndef V16_SCALE_GUEST_H","#define S63_MAX_M")
    part=src[src.index("static uint32_t s63_word("):]
    call=section(part,"int rc=sp_complete(","a->values,s63_witness,0);")+"a->values,s63_witness,0);"
    base+=replace(part,call,"int rc=cm_complete(n,m,a->shape,t,d,a->values,0);")
    require(not any(t in base for t in ("PowerTerm","PowerCell","s63_terms","sp_complete(")),"Full tables")
    return base


def core(config=DEFAULT):
    base=b.core()
    require(digest(base.encode())==PRIOR["layout"]["source"] and base.endswith(b.body()),"Core drift")
    return base[:-len(b.body())]+body(config)


def host_legacy(stack):
    unit=stack.enter_context(p.MathUnit(legacy(True)))
    fn=unit.function("host_phase",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR)
    admit=unit.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32)
    poison=unit.function("poison",None,U32)
    addr=unit.function("cm_base",PTR)()
    require(addr and addr%8==0,"Shared bank alignment")
    return (fn,admit,poison),addr,dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


class Native:
    def __init__(self,stack,config=DEFAULT,fault=None,addr=None,probe=""):
        source=op.math_services()+"\n#define S63_HOST\n"+body(config,True,fault)+b.HOST+probe
        self.unit=unit=stack.enter_context(p.MathUnit(source))
        self.guard=None
        if addr is None:
            self.guard=p.Guard(POOL)
            addr=self.guard.addr
        size=unit.function("cm_attach",U32,PTR)(addr)
        require(addr and addr%8==0 and 0<size<=POOL,"Native storage")
        self.image=dict(source=unit.source_sha256,assembly=unit.assembly_sha256,bytes=size)
        self.count=unit.function("cm_count",U32,U32)
        self.entry=(unit.function("host_scale",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR,U32),
                    unit.function("v11_external_route_ok",c.c_int,U32,PTR,U32))

    def stats(self):
        if self.guard:
            self.guard.verify()
        return [self.count(k) for k in range(5)]


def assembly(source):
    b.build.compile_unit(source)
    flags=[x for x in b.build.flags() if x!="-Werror"]
    proc=subprocess.run(["gcc","-pipe",*flags,"-Wstack-usage=1","-S","-o","-","-x","c","-"],input=source,
                        text=True,capture_output=True,check=True,cwd=HERE,env=dict(os.environ,LC_ALL="C"),timeout=120)
    asm=proc.stdout
    objects={k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",asm)}
    frames={}
    for segment in proc.stderr.split("In function ")[1:]:
        val=re.search(r"stack usage (?:is|might be) (\d+) bytes",segment)
        if val:
            frames[segment.splitlines()[0].split("'")[1]]=int(val[1])
    return asm,dict(source=digest(source.encode()),assembly=digest(asm.encode()),symbols=objects,frames=frames,
                    static=sum(objects.values()))


def compiler(config=DEFAULT):
    asm,reg=assembly(core(config))
    other,old=assembly(legacy())
    expected={k:v for k,v in PRIOR["layout"]["symbols"].items()
              if k.startswith("g_v11_") or k in ("g_payload_op","stage_commits")}
    symbols=dict(OLD["symbols"])
    symbols["shared"]=symbols.pop("v16_store")
    require(reg["symbols"]==expected and old["symbols"]==symbols and symbols["shared"]==POOL,"Static objects")
    require("s63_leaf:" in asm and not re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",asm),"Freestanding")
    require("cm_memory" in asm and re.search(r"\.size\s+cm_memory,\s*4\b",other)
            and re.search(r"cm_memory:\s+\.long\s+shared\b",other),"Shared address")
    require("s63_leaf" in reg["frames"] and max(reg["frames"].values())<65536,"Missing frame")
    return dict(registry=reg,legacy=old,pointer=4,saved_static=PRIOR["layout"]["static"]-reg["static"])
