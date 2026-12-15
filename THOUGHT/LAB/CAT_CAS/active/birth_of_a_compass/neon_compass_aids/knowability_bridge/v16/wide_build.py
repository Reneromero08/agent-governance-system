"""Generate the optional S641 standalone candidate from pinned original solver code.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: execute the complete OP11 numerical calculation at over 520000 active variables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/check_wide.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
"""

import ctypes as c
import hashlib
import json
import re
import struct
from time import perf_counter_ns as now

import compact_build as d
from compact_build import b,p,op,phase,HERE,require,replace,digest,section,U32,PTR

N=524287
M=524287
D=9437184
U=2*D//3+3*M
MAX_WIRE=140000
CACHE=1
ALIASES=r"""
#define sp_u (WL.tmp.vec.extreme)
#define sp_nu (WL.tmp.vec.nu)
#define sp_sum (WL.tmp.vec.sum)
#define s63_witness (WR.witness)
#define s63_answer (WM.answer)
"""
ADMIT=r"""
static int s63_admit(const uint8_t *p,unsigned size) {
    if (size<16U || s63_word(p)!=0x31343653U) return 0;
    unsigned n=s63_word(p+4),m=s63_word(p+8);
    if (n<3 || n>W_N || m>W_M || size!=16U+12U*m) return 0;
    return pp_size(n,m,(const WLit *)(p+16U),12U*m,WP.head,W_N+1U)>=0;
}
"""
COMPLETE=r"""
static int w_complete(const WLit *lit,unsigned n,unsigned m,unsigned *meta,
                      volatile uint32_t *t,volatile uint32_t *d,uint32_t seed,uint32_t *out) {
    uint32_t stamp;
    if (!w_index(lit,n,m,meta,&stamp)) return -1;
    for (unsigned k=0;k<12U;++k)
        if (!w_step(lit,n,meta,k,t,&stamp)) return -2;
    if (!w_weights(n,meta[1],stamp)) return -3;
    /* Enter the next phase only once no cursor or spill is live. */
    if (!s63_state(t,d,n,seed,0) || !w_extremes(n,m,lit,out,0)) return -4;
    sp_unpack(lit,m);
    unsigned best=out[1]<out[0];
    sp_cavity(n,m,sp_u[best],sp_u[best^1U],t,d,16U,16U,out,s63_witness);
    if (cav_count_unsat(m,s63_witness)!=out[4]) return -5;
    int rc=sp_certify(n,m,lit,12U*m,WL.tmp.repair,W_WORK,s63_witness,out+12,8U,4096U);
    if (rc<0 || out[4]!=out[12] || cav_count_unsat(m,s63_witness)!=out[13]) return -6;
    return rc+1;
}
"""
ATTACH=r"""
static WideMemory *wide_store;
unsigned wide_attach(void *p) { wide_store=p; return sizeof(WideMemory); }
unsigned wide_size(unsigned k) {
    const uint32_t fields[]={sizeof(WideMemory),sizeof(WM.low),sizeof(WM.high),sizeof(WPlan),
        sizeof(WLate),sizeof(WRefine),sizeof(WVectors),sizeof(WAnswer),sizeof(WRow)};
    return k<9?fields[k]:0U;
}
"""
STATS=r"""
static uint32_t log_words[12][3];
#define W_RECORD(k,a,b,c) do { log_words[k][0]=(a); log_words[k][1]=(b); log_words[k][2]=(c); } while(0)
unsigned wide_stats(unsigned k,unsigned h) { return k<12U && h<3U?log_words[k][h]:0U; }
"""
SHARED=r"""
typedef union { V16Phases legacy; WideMemory solver; } WidePool;
static WidePool shared;
_Static_assert(sizeof(shared)==sizeof(WideMemory),"Pool");
#define v16_store (shared.legacy)
"""


def source(name):
    return (HERE/name).read_text()+"\n"


def legacy(host=False):
    target=(phase.source if host else phase.b.source)(d.METHOD)
    address="void *wide_base(void) { return &shared.solver; }" if host else "WideMemory *const wide_store=&shared.solver;"
    return replace(target,"static V16Phases v16_store;",source("wide_arena.h")+SHARED+address+"\n")


def body(host=False,cache=CACHE,probe="",fault=None):
    require(cache in (0,1,2),"Cache")
    base=b.body()
    require(digest(b.core().encode())==d.PRIOR["layout"]["source"],"S631 source")
    get=lambda start,end:section(base,start,end)
    src=base[:base.index("/* OP11 stage A, restricted")]+source("wide_arena.h")+"#define WM (*wide_store)\n"
    src+=("static WideMemory *wide_store;\n" if host else "extern WideMemory *const wide_store;\n")
    src+="#define PP_LIMIT W_D\n#define W_CACHE "+str(cache)+"\n"
    src+=get("#define PP_SEED","typedef struct { uint32_t dst,src;")
    part=get("static unsigned pp_abs(","static void pp_edge(")
    part=replace(part,"(uint32_t)(v<0?-v:v)","(v<0?0U-(uint32_t)v:(uint32_t)v)")
    part=replace(part,"const int16_t *lit","const WLit *lit")
    part=replace(part,"n>32767U || m>65536U || bytes!=6U*m","n>W_N || m>W_M || bytes!=12U*m")
    src+=replace(part,"d>255U","d>W_DEG")
    src+=(STATS if host else "")+probe+source("wide_power.h")
    if host:
        src+=replace(ATTACH,"static WideMemory *wide_store;","")
    part=get("#define K2_MAX_N 32767U","static uint32_t k2_orient_and_score_evec(")
    part=replace(part,"static volatile uint32_t s63_extra[2][28767];","#define s63_extra (WL.extra)")
    names="v s bc soft base u H Hprior Hreinf h3 hard best".split()
    aliases="".join(f"#define g_cav_{k} (WR.{k})\n" for k in names)
    part=replace(part,get("static int16_t  g_cav_v[","static inline uint32_t mag_to_theta_q32("),aliases)
    require(part.count("int16_t v0 = g_cav_v")==2,"Indices")
    part=part.replace("int16_t v0 = g_cav_v","int32_t v0 = g_cav_v")
    part=part.replace("#define K2_MAX_N 32767U","#define K2_MAX_N W_N")
    part=replace(part,"#define CAV_MAX_VARS    32767U","#define CAV_MAX_VARS    W_N")
    part=replace(part,"#define CAV_MAX_CLAUSES 65536U","#define CAV_MAX_CLAUSES W_M")
    src+=replace(part,"static uint32_t g_cav_ntemps = 4U;","#define g_cav_ntemps 4U")+ALIASES
    src+=get("static void k2_evec_to_soft_q15(","/* OP11 stages B and C")
    src+=source("wide_solver.h")
    src+=replace(get("static uint32_t sp_advance(","static int sp_weights("),"sp_advance(uint32_t","sp_advance(uint64_t")
    part=get("static int sp_extremes(","static void sp_cavity(")
    part=replace(part,"sp_extremes(uint32_t n,uint32_t m,PowerCell *cells,uint32_t count,",
                 "w_extremes(uint32_t n,uint32_t m,const WLit *lit,")
    part=replace(part,"sp_advance(n*(n-1U)/2U)","sp_advance(((uint64_t)n*(n-1U))>>1)")
    loop=section(part,"            for (uint32_t k=0;k<count;++k) {","            uint64_t norm2=0,u2=0;")
    edges=d.EDGES.replace("CM.","WI.").replace("cm_col(","w_col(").replace(">>16;",">>19;")
    src+=replace(replace(part,loop,edges),"k2_orient_and_score_evec(n,m,u)","w_orient(n,m,lit,u)")
    part=get("static void sp_cavity(","int sp_solve(")
    src+=part.replace("int16_t","WLit")
    part=get("/* Optional certification after","int sp_complete(")
    part=part.replace("int16_t","WLit")
    src+=replace(part,"n>32767 || m>65536","n>W_N || m>W_M")
    part=base[base.index("static uint32_t s63_word("):]
    # The wrapper retained only the conditional guarding registration.
    require(part.rstrip().endswith("#endif\n#endif"),"Header boundary")
    part=part.rstrip()[:-len("#endif")]
    part=replace(part,section(part,"static int s63_admit(","int v11_external_route_ok"),ADMIT)
    part=replace(part,"op!=63U","op!=64U")
    part=part.replace(r'\"opcode\":63,',r'\"opcode\":64,')
    part=replace(part,'{63U,"S631_SPARSE_K2"','{64U,"S641_WIDE_K2"')
    part=replace(part,"static void s63_reject(",COMPLETE+"\nstatic void s63_reject(")
    part=replace(part,"if (!s63_state(t,d,n,seed,0))","if (!s63_state(t,d,n<4000U?n:4000U,seed,0))")
    part=replace(part,"S63Answer *a=&s63_answer;","WAnswer *a=&s63_answer;")
    call=section(part,"int rc=sp_complete(","a->values,s63_witness,0);")+"a->values,s63_witness,0);"
    src+=replace(part,call,"int rc=w_complete((const WLit *)(p+16U),n,m,a->shape,t,d,seed,a->values);")
    require("S631" not in src and "s63_lit" not in src,"Narrow leaf")
    if fault:
        src=fault(src)
    return src


def core(cache=CACHE):
    base=b.core()
    require(base.endswith(b.body()),"Assembly template")
    return replace(base[:-len(b.body())],"hdr.opcode==63U","hdr.opcode==64U").replace(
        "invalid_s631_header","invalid_s641_header")+body(cache=cache)


def compiler():
    asm,reg=d.assembly(core())
    _,bank=d.assembly(legacy())
    require("s63_leaf:" in asm and "wide_store" in asm and "s63_leaf" in reg["frames"] and
            max(reg["frames"].values())<65536 and
            not re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",asm),"Compiler contract")
    require(reg["symbols"]==json.loads((HERE/"check_compact.json").read_bytes())["layout"]["registry"]["symbols"],
            "Uncharged registry")
    expected=dict(d.OLD["symbols"])
    expected.pop("v16_store")
    require({k:x for k,x in bank["symbols"].items() if k!="shared"}==expected and
            bank["symbols"]["shared"]<=53*1024**2,"Uncharged legacy bank")
    return dict(registry=reg,legacy=bank,pointer=4,combined=reg["static"]+bank["static"])


def packet(n,rows,seed):
    require(rows.dtype==p.np.dtype("<i4") and rows.shape==(len(rows),3),"Signed triples")
    return op.packet(64,struct.pack("<4sIII",b"S641",n,len(rows),seed)+rows.tobytes(),seed,"S641")


class Native:
    def __init__(self,stack,cache=CACHE,addr=None,probe="",fault=None):
        code=op.math_services()+"\n#define S63_HOST\n"+body(True,cache,probe,fault)+b.HOST
        self.unit=unit=stack.enter_context(p.MathUnit(code))
        sizes=unit.function("wide_size",U32,U32)
        self.sizes=[sizes(k) for k in range(9)]
        self.guard=None
        if addr is None:
            self.guard=p.Guard(self.sizes[0])
            addr=self.guard.addr
        require(addr and addr%8==0 and self.sizes[0]==unit.function("wide_attach",U32,PTR)(addr),"Alignment")
        self.image=dict(source=unit.source_sha256,assembly=unit.assembly_sha256,sizes=self.sizes)
        self.stats=unit.function("wide_stats",U32,U32,U32)
        self.fn=unit.function("host_scale",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR,U32)
        self.admit=unit.function("v11_external_route_ok",c.c_int,U32,PTR,U32)

    def invoke(self,pkt,ok=True,route=0,stale=False):
        require(80<=len(pkt)<=80+12*M,"Test envelope")
        seed=struct.unpack_from("<I",pkt,56)[0]
        primary,diag=op.tapes(seed)
        if stale:
            primary=primary[:-1]+bytes([primary[-1]^1])
        data,t,dst,out=[p.Guard(z) for z in (len(pkt),16384,16384,MAX_WIRE)]
        for guard,x in ((data,pkt),(t,primary),(dst,diag)):
            c.memmove(guard.addr,x,len(x))
        bind=b"".join(hashlib.sha256(x).digest() for x in (primary,pkt,b"abc"))
        commits=U32()
        start=now()
        allowed=self.admit(64,data.addr+64,len(pkt)-64)
        size=self.fn(t.addr,dst.addr,data.addr,len(pkt),bind,out.addr,MAX_WIRE,c.byref(commits),route)
        ns=now()-start
        require(0<size<=MAX_WIRE and commits.value==int(ok) and (allowed or not ok),"Leaf completion")
        for guard in (data,t,dst,out,self.guard):
            if guard:
                guard.verify()
        require(c.string_at(data.addr,len(pkt))==pkt and c.string_at(t.addr,16384)==primary
                and c.string_at(dst.addr,16384)==diag,"Restoration")
        rounds=[[self.stats(i,j) for j in range(3)] for i in range(12)] if ok else []
        return c.string_at(out.addr,size),ns,bool(allowed),rounds


if __name__=="__main__":
    print(json.dumps(compiler(),sort_keys=True))
