"""Generate exact signed message kernels and a phase-shared solver build.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: specialize the shared Bethe and reinforced BP loop with a message-based inverse
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/cavity_build.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import ctypes as c
import functools
import hashlib
import re
import struct

import multiplicity_build as b
from multiplicity_build import z,g,native,op,read,digest,require,HERE,PTR,U32,MathUnit,replace,section,DENSE

START="static const int16_t TANH_Q15_LUT[257]"
BEFORE="static uint32_t g_cav_base[CAV_MAX_VARS];"
END="static void run_op_wall4_bethe_rbp("
MODES=("interp","tanh","positive","signed")
PLANS=(DENSE,g.FAST,g.SMALL)
LABEL={DENSE:"compiled",g.FAST:g.FAST,g.SMALL:g.SMALL}
EXTRA=(0,65536,196608,327680)
OLD_ADMIT="""        return a <= CAV_MAX_VARS && b <= CAV_MAX_CLAUSES &&
               16ULL + 2ULL*(a + (a&1U)) + 6ULL*b <= len;"""
ADMIT="""        if (a>CAV_MAX_VARS || b>CAV_MAX_CLAUSES) return 0;
        uint32_t pos=16U+2U*(a+(a&1U));
        if (pos+6U*b!=len) return 0;
        for (uint32_t i=0;i<3U*b;++i) {
            int32_t v=rd_i16(pay+pos+2U*i);
            if (!v || v< -(int32_t)a || v>(int32_t)a) return 0;
        }
        return 1;"""


@functools.lru_cache(maxsize=1)
def math_source():
    return section(z.b.ritz.original(),START,END)


def knots():
    arrays=re.findall(r"static const int16_t \w+_LUT\[257\] = \{([^}]+)\}",math_source())
    rows=tuple(tuple(map(int,re.findall(r"-?\d+",s))) for s in arrays)
    require(len(rows)==3 and all(len(r)==257 and r[0]==0 and list(r)==sorted(r) for r in rows)
            and [r[-1] for r in rows]==[32767,16986,15567],"Unexpected knot tables")
    return rows


@functools.lru_cache(maxsize=4)
def tables(mode):
    rank=MODES.index(mode)
    result=[]
    def emit(name,row,bound,signed=False):
        def value(v):
            x=v-65536 if v>=32768 else v
            a=min(bound,abs(x))
            k,l=divmod(a,128)
            y=((128-l)*row[k]+l*row[k+1])//128
            return -y if x<0 else y
        data=[str(value(i)) for i in range(65536 if signed else 32768)]
        result.append("static const int16_t cv_"+name+"["+str(len(data))+"]={\n"+
                      "".join(",".join(data[i:i+32])+",\n" for i in range(0,len(data),32))+"};\n")
        return 2*len(data)
    t,a,l=knots()
    count=0
    if rank:
        count+=emit("signed_t" if rank==3 else "t",t,32767,rank==3)
    if rank>=2:
        count+=emit("signed_a" if rank==3 else "a",a,32752,rank==3)+emit("l",l,32752)
    require(count==EXTRA[rank],"Expansion size")
    return "".join(result)


def engine(mode,occupied=True):
    require(type(occupied) is bool,"Schedule")
    return (f"#define CV_OCCUPIED {int(occupied)}\n#define CV_TABLES {MODES.index(mode)}\n"+
            tables(mode)+(HERE/"cavity_engine.h").read_text()+"\n")


def adapt(s,plan,mode,occupied):
    require(plan in PLANS and section(s,START,END)==math_source(),"Cavity parent")
    s=replace(s,section(s,BEFORE,END),engine(mode,occupied))
    field="        int32_t Y[K2_MAX_N][K2_MAX_N];"
    if plan==DENSE:
        s=replace(s,field[4:],"    union { int32_t Y[K2_MAX_N][K2_MAX_N]; CVWork cavity; };")
        member="upper.matrix"
    else:
        s=replace(s,field,field+"\n        CVWork cavity;")
        member="mat"
    slot="static V16Phases v16_store;"
    s=replace(s,slot,slot+"\nstatic inline CVWork *cv_work(void) { return &v16_store.basis."+member+".cavity; }")
    return replace(s,OLD_ADMIT,ADMIT)


def dispatch(s):
    a="case 11: run_op_wall4_standalone("
    args=section(s,a,"\n")[len(a):]
    return replace(s,a,"case 4: run_op_wall4_bethe_rbp("+args+"\n"+a)


def source(plan,mode,occupied=True,host=False):
    s=b.source(plan,"half",host)
    parent=(read("check_multiplicity")["images"] if host else
            read("multiplicity_guest_plan")["layouts"])[LABEL[plan]]
    require(digest(s.encode())==parent["source"],"Grouped parent")
    s=adapt(s,plan,mode,occupied)
    return dispatch(s) if host else s


def layout(plan,mode,occupied=True):
    obj=z.assembly(source(plan,mode,occupied))
    old=read("multiplicity_guest_plan")["layouts"][LABEL[plan]]
    symbols=dict(old["symbols"])
    for name in ("base","u","H","Hprior","Hreinf","h3","hard","best"):
        del symbols["g_cav_"+name]
    require(obj["symbols"]==symbols and old["static_bytes"]-obj["static_bytes"]==62352,"Unexpected static arrays")
    return obj


class Candidate(b.Candidate):
    def __init__(self,stack,plan,mode,occupied=True):
        self.unit=u=stack.enter_context(MathUnit(source(plan,mode,occupied,True)))
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.entry=(u.function("host_phase",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),
                    u.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32),u.function("poison",None,U32))
        self.done=u.function("basis_committed",U32)
        require(u.function("basis_size",U32)()==(9715680 if plan==DENSE else z.size(plan)),"Layout")


class Direct(native.Job):
    """Standalone OP4 only. Keep the original Job.invoke guards and receipt checks."""
    def __init__(self,pkt,unseeded=False):
        self.code=struct.unpack_from("<I",pkt,12)[0]
        require(self.code==4 and pkt[:8]==b"HOLO140\0" and len(pkt)>=80,"Direct packet")
        self.pkt,self.base=pkt,None
        if unseeded:
            self.primary,self.diag=(hashlib.shake_256(tag+pkt).digest(16384) for tag in (b"primary",b"diagnostic"))
        else:
            self.primary,self.diag=op.tapes(struct.unpack_from("<I",pkt,56)[0])
        self.bind=b"".join(hashlib.sha256(x).digest() for x in (self.primary,pkt,b"abc"))
        self.left,self.right=b"\xd3"*32,b"\x79"*32
        self.data=(native.U8*(len(pkt)+64)).from_buffer_copy(self.left+pkt+self.right)
        self.t,self.d,self.out=((native.U8*16448)() for _ in range(3))
        self.args=(c.byref(self.t,32),c.byref(self.d,32),c.byref(self.data,32),len(pkt),self.bind,
                   c.byref(self.out,32),16384,None)


if __name__=="__main__":
    for plan in PLANS:
        print(plan,layout(plan,"positive")["static_bytes"])
