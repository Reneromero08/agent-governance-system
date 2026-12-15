"""Compare every permitted pair seed against the original sequential generator.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/duplex_generator.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
import ctypes as c
import itertools
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now

import duplex_build as f
from duplex_build import p,d,require,digest,HERE,PTR,U32
from power_pairs import np

MAX=32767*32766//2
STUDY=((520,122085),(4000,82718),(16641,1093990),(32767,681613))
ORDER=("skip","eight","nine")
ORDERS=tuple(itertools.permutations(ORDER))
WRAPPER=r"""
#include <stdint.h>
static struct { uint32_t reverse[2048][2]; } CM;
@INITIAL@
@TABLE@
int all(unsigned n,uint32_t *digest) {
    if (n>CM_N*(CM_N-1U)/2U) return 0;
    du_seed_table();
    uint32_t s=PP_SEED,tag=du_seed_tag(),sum=0;
    for (unsigned i=0;i<n;++i) {
        s=1664525U*s+1013904223U;
        int32_t x=(int32_t)((s>>20)&2047U)-1024;
        if (du_seed(i)!=x) return 0;
        sum+=s^(uint32_t)x;
    }
    *digest=sum;
    return tag==du_seed_tag();
}
int selected(const uint32_t *keys,unsigned count,int32_t *out,unsigned use) {
    if (use) du_seed_table();
    uint32_t code=use?du_seed_tag():0;
    for (unsigned k=0;k<count;++k) {
        if (keys[k]>=CM_N*(CM_N-1U)/2U) return 0;
        out[k]=use?du_seed(keys[k]):pp_initial(keys[k]);
    }
    return !use || code==du_seed_tag();
}
"""


def build(stack,width):
    src=d.b.body()
    old=d.section(src,"#define PP_SEED","typedef struct { uint32_t dst,src;")
    old+=d.section(src,"static int32_t pp_initial(","static void pp_sift(")
    table=f"#define CM_N 32767U\n#define DU_WIDTH {width}U\n"+(HERE/"duplex_seed.h").read_text()
    unit=stack.enter_context(p.MathUnit(WRAPPER.replace("@INITIAL@",old).replace("@TABLE@",table)))
    return (unit.function("all",c.c_int,U32,PTR),unit.function("selected",c.c_int,PTR,U32,PTR,U32),
            dict(source=unit.source_sha256,assembly=unit.assembly_sha256))


def fixture(j):
    n,count=STUDY[j]
    rng=np.random.default_rng(0x44750000+j)
    size=n*(n-1)//2
    keys=np.sort(rng.choice(size,size=count,replace=False,shuffle=False)).astype("<u4")
    keys[0]=0
    keys[-1]=size-1
    require(np.all(keys[1:]>keys[:-1]),"Ordering")
    return keys


def metrics(rows):
    return {k:[median(a/b for a,b in zip(r["ns"]["skip"],r["ns"][k],strict=True))
               for r in rows] for k in ORDER[1:]}


def run():
    images={}
    with ExitStack() as st:
        cases=[]
        full={}
        entries={}
        for label,width in (("eight",8),("nine",9)):
            check,fn,images[label]=build(st,width)
            entries[label]=fn
            crc=U32()
            start=now()
            require(check(MAX,c.byref(crc))==1,"Seed "+label)
            full[label]=dict(sum=crc.value,total_ns=now()-start,count=MAX,
                             table_bytes=8*(3*(1<<width)+(1<<(29-3*width))))
        require(full["eight"]["sum"]==full["nine"]["sum"],"Different checksum")
        entries["skip"]=entries["eight"]
        for j,(n,count) in enumerate(STUDY):
            keys=fixture(j)
            before=digest(keys.tobytes())
            buf=p.Guard(4*count)
            expect=None
            ns={k:[] for k in ORDER}
            for order in ORDERS:
                for k in order:
                    start=now()
                    rc=entries[k](keys.ctypes.data,count,buf.addr,k!="skip")
                    ns[k].append(now()-start)
                    buf.verify()
                    out=buf.sha()
                    if expect is None:
                        expect=out
                    require(rc==1 and out==expect and digest(keys.tobytes())==before,"Generator readout")
            cases.append(dict(n=n,count=count,input=before,output=expect,ns=ns))
    files=(Path(__file__),HERE/"duplex_seed.h",HERE/"power_pairs.h",HERE/"check_compact.json")
    return dict(scope="Host generator only, including table construction and two tag scans. Hash checks outside clocks.",
                entries=images,full=full,rows=cases,summary=metrics(cases),
                sources={f.name:digest(f.read_bytes()) for f in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
