"""Inject paired and independent faults into actual routed solver stages.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: refuse inconsistent message sums and test full rollback, bus state and retries
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_cavity.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import ctypes as c
import hashlib
import json
import re
import struct

import basis_stage as stage
import cavity_guard as cg
from cavity_guard import cb,z,require,replace,digest,MathUnit,PTR,U32,native,g
from cavity_time import verify4,oracle
from cavity_search import chosen

FAULTS={14:"paired",15:"sum",16:"inverse",17:"sign"}
SEED=0x754a0000+800


def source(mode):
    s=cb.source(g.FAST,mode,True,True)
    # Reuse the same registry, snapshot, bus wrapper and fault switches as
    # the previous stage campaign. The new core requires seven completions.
    s=stage.adapter(s,False)
    s=replace(s,z.AUTO,cg.AUTO)
    s=cg.harden(s,True)
    s=replace(s,"static unsigned fault;","")
    s=replace(s,"static unsigned cv_error;","static unsigned cv_error;\nstatic unsigned fault;")
    s=replace(s,"CV_ADD(v[0],p-a);","if (fault!=14 || j) CV_ADD(v[0],p-a);")
    s=replace(s,"tape[g_cav_v[j][a]]-=","if (fault!=14 || j || a) tape[g_cav_v[j][a]]-=")
    s=replace(s,"                    if ((uint32_t)w->sum[i]!=w->field[i]) {",
              """                    if (fault==15 && !i && !step) w->sum[i]^=1;
                    if ((uint32_t)w->sum[i]!=w->field[i]) {""")
    s=replace(s,"            CV_CLOSED(t,bp,n,tape);",
              "            if (fault==16 && n) tape[0]+=1U;\n            CV_CLOSED(t,bp,n,tape);")
    for name in cg.NAMES:
        start=s.index("static void run_op_"+name+"(")
        end=s.index("\n}",start)
        fn=s[start:end]
        token="    if (!bk_matches(" if name in z.NAMES else "    if (cv_error || !restored_exact"
        fn=replace(fn,token,"    if (fault==17 && n_vars) clean_best[0]=0;\n"+token)
        s=s[:start]+fn+s[end:]
    wrapper=z.build.pin(z.b.WRAPPER,z.build.CONTROL["full_source_sha256"][z.b.WRAPPER.name])
    # OP4 and OP11 have identical registered tape ranges and bus masks.
    regs=[re.findall(r"REG_OP\(\s*"+str(op)+r'U, "[^"]+",\s*(.*?), (run_op_\w+)\);',wrapper)[0]
          for op in (4,11)]
    require(regs[0][0]==regs[1][0],"Direct descriptor")
    case,=[line for line in s.splitlines() if "case 11: g_v11_mods" in line]
    new=case.replace("case 11:","case 4:").replace("{11U,","{4U,").replace(regs[1][1],regs[0][1])
    require("{4U," in new and regs[0][1] in new,"Adapter")
    return replace(s,case,new+"\n"+case)


def direct():
    problem=oracle.draw(SEED,9,39)
    pkt=cb.op.packet(4,oracle.pack(problem,7,9),SEED,"cv_stage")
    job=cb.Direct(pkt,True)
    job.base=(U32*8).from_buffer_copy(job.primary[16000:16032])
    value=struct.pack("<8I",*(x^y for x,y in zip(job.base,z.phase.BUS,strict=True)))
    job.primary=job.primary[:16000]+value+job.primary[16032:]
    job.bind=hashlib.sha256(job.primary[:16000]).digest()+job.bind[32:]
    job.args=(*job.args[:4],job.bind,*job.args[5:7],job.base)
    return job,problem


class Checked(stage.Stage):
    def __init__(self,stack,mode):
        u=stack.enter_context(MathUnit(source(mode)))
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.entry=(u.function("host_stage",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),
                    u.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32),None)
        self.set=u.function("host_set_fault",None,U32)
        self.flags=u.function("host_flags",U32)
        self.done=u.function("basis_committed",U32)

    def good(self,job,problem):
        if job.code!=4:
            return self.positive(job)
        self.set(0)
        reply,_=job.invoke(self.entry)
        require(self.flags()==self.done()==1,"Direct commit")
        verify4(job,problem,reply[0])
        return reply

    def reject(self,job,fault):
        self.set(fault)
        for a,p in ((job.t,job.primary),(job.d,job.diag),(job.out,bytes(16384))):
            c.memmove(a,job.left+p+job.right,16448)
        start=stage.time.perf_counter_ns()
        length=self.entry[0](*job.args)
        elapsed=stage.time.perf_counter_ns()-start
        flags=self.flags()
        commits=self.done()
        require(0<length<=16384 and bytes(job.data)==job.left+job.pkt+job.right,"Input")
        require(bytes(job.t)==job.left+job.primary+job.right,"Rollback")
        diag,out=bytes(job.d),bytes(job.out)
        require(all(p.startswith(job.left) and p.endswith(job.right) for p in (diag,out)),"Bounds")
        require(commits==0 and flags==(6 if fault==16 else 2),
                "Invalid refusal "+str((job.code,fault,flags,commits)))
        expected="invalid_lanczos_basis" if fault==17 and job.code in z.CODES else "inconsistent_cavity"
        wire=out[32:32+length]
        require(wire==cb.op.seal.frame({"error":expected},True),"Tentative result leaked")
        return dict(kind=FAULTS[fault],flags=flags,commits=commits,packet=digest(wire),
                    diag=digest(diag[32:-32]),reject_ns=elapsed)


def run(stack):
    control=Checked(stack,chosen())
    rows=[]
    for code in cg.CODES:
        job,problem=direct() if code==4 else (stage.packet(code,20),None)
        normal=control.good(job,problem)
        rejected=[]
        for f in ((14,15,16,17) if code==4 else (15,16,17)):
            rejected.append(control.reject(job,f))
            require(control.good(job,problem)==normal,"Changed retry")
        prior=[]
        if code in z.CODES:
            for f in (3,7,8,9,11):
                prior.append(control.refuse(job,f))
                require(control.good(job,problem)==normal,"Changed recovery")
        rows.append(dict(code=code,packet=digest(job.pkt),answer=list(map(digest,normal)),failures=rejected,prior=prior))
    return dict(image=control.info,rows=rows)
