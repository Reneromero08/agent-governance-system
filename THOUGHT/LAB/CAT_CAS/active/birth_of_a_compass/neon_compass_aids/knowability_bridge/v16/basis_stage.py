"""Exercise positive completion and recovery in the real stage body.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: refuse damaged projections and invalid witness counts before committing any routed stage
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/basis_stage.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
import re
import resource
import time

import basis_guard as g
from basis_guard import z,require,replace,digest,HERE
from basis_build import native,phase,op,PTR,U32,section,build

FAULTS=("clean","tag","length","projection","norm","invalid_sign","wrong_count",
        "missing","duplicate","work","reserved","bus","base","pipeline")
REGISTRY=r"""
static HoloModuleDesc g_v11_mods[1];
static uint32_t g_payload_op[1];
static uint32_t g_v11_stage_snapshot[HOLO_V11_TAPE_CELLS];
static unsigned stage_flags;
unsigned host_flags(void) { return stage_flags; }
void host_set_fault(unsigned f) { fault=f; }
"""
CALL=r"""
int host_stage(volatile uint32_t *t,volatile uint32_t *d,const uint8_t *p,unsigned n,
               const uint8_t *binding,uint8_t *out,unsigned limit,const uint32_t *bus) {
    if (!bus || n<64 || rd_u32(p+20)!=n-64) return -1;
    uint32_t code=rd_u32(p+12);
    if (!v11_legacy_admit(code,p+64,n-64)) return -1;
    switch (code) {
@CASES@
    default: return -1;
    }
    host_primary=t; host_diag=d;
    host_bytes=out; host_size=0; host_cap=limit;
    g_in_pipeline=1;
    for (unsigned j=0;j<8;++j) g_bus_base[j]=bus[j];
    g_lcg=0x12345678U;
    HoloStageResult result;
    unsigned ok=v11_execute_stage(g_v11_mods,t,d,p+64,n-64,binding,binding+32,
                                  p+24,n,binding+64,&result);
    stage_flags=ok|((unsigned)result.refused<<1)|((unsigned)result.dirty<<2)|
                ((unsigned)result.bus_violation<<3);
    for (unsigned j=0;j<8;++j) if (g_bus_base[j]!=bus[j]) return -1;
    if (!g_in_pipeline || host_size>host_cap) return -1;
    return (int)host_size;
}
"""
PRE=r"""    if (fault==1) bk_side(0)->tag^=1;
    if (fault==2) bk_side(0)->used=BK_SLOTS+1U;"""
AFTER=r"""        if (fault==3) bk_store_word(0,Np,0,(uint32_t)bk_word(0,Np,0)^1U);
        if (fault==4) ritz_norm[0]^=1U;"""
END=r"""    if (fault==7) return;
    if (fault==8) v11_leaf_complete();
    if (fault==9) tape[3999]^=1;
    if (fault==10) tape[4095]^=1;
    if (fault==11) tape[4000]^=1;
    if (fault==12) g_bus_base[4]^=1;
    if (fault==13) g_in_pipeline=0;
    v11_leaf_complete();"""


def adapter(s,guarded=True):
    core=z.core()
    abi="holo_v11_abi.h"
    header=build.pin(build.D/abi,build.CONTROL["full_source_sha256"][abi])
    header="\n".join(line for line in header.splitlines() if "_ADDR " not in line and
                     "v11_outb(" not in line and "v11_inb(" not in line)
    wrapper=build.pin(z.b.WRAPPER,build.CONTROL["full_source_sha256"][z.b.WRAPPER.name])
    services=section(wrapper,"void     v11_sha256_bytes(","int32_t  v11_q_exp_neg_q15")
    complete=section(core,"static unsigned stage_commits;","const char *v11_leaf_admission(")
    stage=section(core,"int v11_execute_stage(","/* OP 42:")
    api=header+"\n"+complete+"""
static unsigned fault;
#define bk_committed stage_commits
unsigned basis_committed(void) { return stage_commits; }
unsigned basis_size(void) { return sizeof(v16_store); }
"""
    if guarded:
        s=g.harden(s)
        probe="    if (!bk_matches(pay+"
        s=z.b.ritz.four(s,probe,"""    if (fault==5) clean_best[0]=0;
    if (fault==6) best_final^=1U;
"""+probe)
    s=replace(s,z.HOST,api)
    s=z.b.ritz.four(s,z.START,z.START+"\n"+PRE)
    token="        if (!bk_project(V,ord,Np,ritz_norm)) goto bk_failed;"
    s=z.b.ritz.four(s,token,token+"\n"+AFTER)
    s=z.b.ritz.four(s,"    v11_leaf_complete();\n    return;\nbk_failed:",END+"\n    return;\nbk_failed:")
    calls=[]
    for code in native.K2:
        spec,=re.findall(r"REG_OP\(\s*("+str(code)+r"U,.*?)\);",wrapper)
        a,b=spec.rsplit(", ",1)
        a,rest=a.split("U, ",1)
        fields=rest.rsplit(",",2)
        init=f"{a}U,{fields[0]},HOLO_RET_EXACT_SHA256,{fields[1]},{fields[2]},0U,{b}"
        calls.append(f"    case {code}: g_v11_mods[0]=(HoloModuleDesc){{{init}}}; break;")
    s+="\n"+services+REGISTRY+stage+CALL.replace("@CASES@","\n".join(calls))
    require(all(k not in s for k in ("outb(","inb(","kmain(","0x04000000U","0x04100000U")),"Service")
    return s


class Stage:
    def __init__(self,stack,k,guarded=True):
        self.impl=z.Candidate(stack,k,change=lambda s:adapter(s,guarded))
        u=self.impl.unit
        self.entry=(u.function("host_stage",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),*self.impl.entry[1:])
        self.set=u.function("host_set_fault",None,U32)
        self.flags=u.function("host_flags",U32)
        self.done=self.impl.done

    def positive(self,job,fault=0):
        self.set(fault)
        reply,_=job.invoke(self.entry)
        require(self.flags()==self.done()==1,"Missing stage success")
        g.check(job.code,job.pkt[64:],reply[0],True)
        return reply

    def refuse(self,job,fault):
        self.set(fault)
        for target,raw in ((job.t,job.primary),(job.d,job.diag),(job.out,bytes(16384))):
            c.memmove(target,job.left+raw+job.right,16448)
        n=self.entry[0](*job.args)
        flags=self.flags()
        commits=self.done()
        require(0<n<=16384 and bytes(job.data)==job.left+job.pkt+job.right,"Packet bounds")
        require(bytes(job.t)==job.left+job.primary+job.right,"Incomplete rollback")
        diag,out=bytes(job.d),bytes(job.out)
        require(all(b.startswith(job.left) and b.endswith(job.right) for b in (diag,out)),"Red zones")
        require(flags==({9:4,10:4,11:8,12:8}.get(fault,2)) and
                commits==(2 if fault==8 else int(9<=fault<=12)),"Failure type "+str((fault,flags,commits)))
        reply=out[32:32+n]
        if fault<=6:
            require(diag[32:-32]==job.diag and reply==op.seal.frame({"error":"invalid_lanczos_basis"},True),
                    "Early recovery touched diagnostic tape or emitted success")
        else:
            require(json.loads(reply.splitlines()[1])["opcode"]==job.code,"Expected tentative result")
        return [FAULTS[fault],flags,commits,digest(reply),digest(diag[32:-32])]


def packet(code,n):
    seed=0x4b435000+code+n
    data=phase.problem(code,n,82,seed,True)
    return native.Job(op.packet(code,data,seed,"stage"+str(seed)),phase.BUS,True)


def run():
    start=time.perf_counter_ns()
    records={}
    images={}
    with ExitStack() as stack:
        plain=Stage(stack,g.FAST,False)
        images["unguarded"]=plain.impl.info
        # An intact final answer alone cannot attest to the internal data.
        case=packet(22,20)
        a=plain.positive(case)
        b=plain.positive(case,3)
        control=[list(map(digest,v)) for v in (a,b)]
        for key in g.CHECKED:
            stage=Stage(stack,key)
            images[key]=stage.impl.info
            rows=[]
            for code,n in [*((c,20) for c in native.K2),(22,368)]:
                job=packet(code,n)
                good=stage.positive(job)
                require(good==plain.positive(job),"Changed stage")
                bad=[]
                if code in z.CODES:
                    ids=range(1,len(FAULTS)) if n==20 else (1,2,3,4,6,7)
                    for fault in ids:
                        bad.append(stage.refuse(job,fault))
                        require(stage.positive(job)==good,"Restart after refusal")
                rows.append(dict(op=code,n=n,input=digest(job.pkt),reply=list(map(digest,good)),faults=bad))
            records[key]=rows
    require(records[g.FAST]==records[g.SMALL],"Different recovery")
    files=(Path(__file__),HERE/"basis_guard.py",HERE/"basis_build.py")
    return dict(unguarded=control,checked=list(g.CHECKED),rows=records[g.FAST],images=images,
                elapsed_ns=time.perf_counter_ns()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={p.name:digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
