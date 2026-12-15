"""Test routed completion, paired omissions, bad reads and exact retry.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reject disturbed real word transfers even when their final tape effect cancels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_transfer.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import ctypes as c
from time import perf_counter_ns as now

import transfer_tune as tune
from transfer_build import cs,cg,cb,z,require,replace,digest,PTR,U32,MathUnit,convert,MODE,g


def source(key):
    method,style=tune.settings(key)
    require(not tune.tr.properties(method)["split"],"Review paired fault before changing schedule")
    s=tune.specialize(convert(cs.source(MODE),method,True),style)
    return s


class Checked(cs.Checked):
    def __init__(self,stack,key,image=None):
        u=stack.enter_context(MathUnit(source(key) if image is None else image))
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.entry=(u.function("host_stage",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),
                    u.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32),None)
        self.set=u.function("host_set_fault",None,U32)
        self.flags=u.function("host_flags",U32)
        self.done=u.function("basis_committed",U32)

    def transient(self,job):
        self.set(18)
        for a,p in ((job.t,job.primary),(job.d,job.diag),(job.out,bytes(16384))):
            c.memmove(a,job.left+p+job.right,16448)
        begin=now()
        length=self.entry[0](*job.args)
        elapsed=now()-begin
        wire=cb.op.seal.frame({"error":"inconsistent_cavity"},True)
        require(self.flags()==2 and self.done()==0 and length==len(wire) and
                bytes(job.out)==job.left+wire+bytes(16384-length)+job.right and
                bytes(job.t)==job.left+job.primary+job.right and bytes(job.data)==job.left+job.pkt+job.right and
                bytes(job.d).startswith(job.left) and bytes(job.d).endswith(job.right),"Bad read published")
        return dict(kind="transient",flags=self.flags(),commits=self.done(),packet=digest(wire),
                    diag=digest(bytes(job.d)[32:-32]),reject_ns=elapsed)


def exercise(control):
    rows=[]
    for code in cg.CODES:
        job,problem=cs.direct() if code==4 else (cs.stage.packet(code,20),None)
        normal=control.good(job,problem)
        failures=[]
        for f in ((14,15,16,17,18) if code==4 else (15,16,17,18)):
            failures.append(control.transient(job) if f==18 else control.reject(job,f))
            require(control.good(job,problem)==normal,"Changed retry")
        prior=[]
        if code in z.CODES:
            for f in (3,7,8,9,11):
                prior.append(control.refuse(job,f))
                require(control.good(job,problem)==normal,"Changed recovery")
        rows.append(dict(code=code,packet=digest(job.pkt),answer=list(map(digest,normal)),failures=failures,prior=prior))
    return dict(image=control.info,rows=rows)
