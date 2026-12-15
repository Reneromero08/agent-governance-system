"""Select a triangular pair product with one shared matrix or direct readback.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: eliminate dense temporaries for the exact and simple integer K2 products
BRANCH_STATUS: OPEN
OFF_MOONSHOT: product timing in isolation
CARRIER: catalytic_tape
GEOMETRY: two pair-vector inputs and output sentinels outside the final tape loop
TAPE-NATIVE LOOP: compare the intermediates here and the tape closures in check_phase.py
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/phase_search.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import ctypes as c
import hashlib
import itertools
import json
from pathlib import Path
import random
from statistics import median,geometric_mean
import struct
import time

import phase_build as b
from phase_build import HERE,section,digest,require
from native_math import MathUnit,PTR,U32

NAMES=("r2",*b.METHODS)
TRAIN=((19,49),(64,190),(126,650),(280,1100),(400,601),(520,3120))
FRESH=((17,61),(43,201),(96,513),(176,704),(254,1024),(339,1780),(519,2800),(520,3200))
MODES=("plain","exact")
START=0x4b320000

ENTRY=r"""
int setup(unsigned n,unsigned m,const int16_t *a) {
    if (!n || n>K2_MAX_N || m>K2_MAX_M) return 0;
    for (unsigned i=0;i<n;++i) g_k2_deg[i]=0;
    for (unsigned i=0;i<3*m;++i) {
        if (a[i]<0 || (unsigned)a[i]>=n) return 0;
        ++g_k2_deg[a[i]];
    }
    g_k2_piv_off[0]=0;
    for (unsigned i=0;i<n;++i) {
        g_k2_cur_p[i]=g_k2_piv_off[i];
        g_k2_piv_off[i+1]=g_k2_piv_off[i]+g_k2_deg[i];
    }
    for (unsigned i=0;i<m;++i) {
        if (a[3*m+i]!=1 && a[3*m+i]!=-1) return 0;
        for (unsigned j=0;j<3;++j) {
            unsigned p=g_k2_cur_p[a[3*i+j]]++;
            g_k2_piv_u[p]=a[3*i+((j+1)%3)];
            g_k2_piv_v[p]=a[3*i+((j+2)%3)];
            g_k2_piv_w[p]=(int8_t)a[3*m+i];
        }
    }
    return 1;
}
void product(unsigned n,unsigned exact,const int32_t *v,const int16_t *q,int32_t *y,unsigned repeat) {
    for (unsigned t=0;t<repeat;++t) {
        if (!exact) {
            k2_matvec_int(n,v,y);
        } else {
            @EXACT@
        }
        __asm__ volatile ("" : : "r"(y) : "memory");
    }
}
"""


def source(method):
    prior=b.ritz.original()
    pre=section(prior,"#define K2_MAX_N ","static uint32_t k2_isqrt32")
    plain=section(prior,"static void k2_matvec_int(","static uint32_t k2_orient_and_score_evec")
    if method=="r2":
        body=plain+section(prior,"static void k2_matvec_exact3p_int(","static void lan_jacobi_int(")
        exact="""for (unsigned i=0;i<n*(n-1U)/2U;++i) g_k2_x[i]=(int32_t)q[i]*4;
            k2_matvec_exact3p_int(n,g_k2_x,y);"""
    else:
        offsets,dense=b.METHODS[method]
        body=f"#define V16_OFFSETS {offsets}\n#define V16_KEEP_PLAIN {dense}\n"
        body+=(HERE/"phase_product.h").read_text()+"\n"+(plain if dense else "")
        exact="v16_exact(n,q,y);"
    pre="\n".join(s for s in pre.splitlines() if not s.startswith("static ") or
                  re_key(s) in body+ENTRY+exact)
    return "#include <stdint.h>\n"+pre+"\n"+body+ENTRY.replace("@EXACT@",exact)


def re_key(line):
    return line.split("[")[0].split()[-1]


def compile_host(stack,k):
    unit=stack.enter_context(MathUnit(source(k)))
    setup=unit.function("setup",c.c_int,U32,U32,PTR)
    run=unit.function("product",None,U32,U32,PTR,PTR,PTR,U32)
    return (setup,run),dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


def fixture(n,m,seed,alias=False):
    rng=random.Random(seed)
    clauses=[]
    for _ in range(m):
        t=rng.choices(range(n),k=3) if alias or n<3 else rng.sample(range(n),3)
        clauses.append((*t,rng.choice((-1,1))))
    size=n*(n-1)//2
    words=rng.randbytes(2*size)
    plain=[rng.randrange(-65536,65537) for _ in range(size)]
    if size>=2:
        words=b"\x00\x80\xff\x7f"+words[4:]
        plain[0],plain[1]=-65536,65536
    return clauses,words,plain


def oracle(n,clauses,values,exact):
    """Tuple-keyed dictionary, full signed arithmetic and independent pair enumeration."""
    keys=list(itertools.combinations(range(n),2))
    x=dict(zip(keys,values,strict=True))
    y=dict.fromkeys(keys,0)
    groups=[[] for _ in range(n)]
    for a,b_,c_,s in clauses:
        groups[a].append((b_,c_,s))
        groups[b_].append((a,c_,s))
        groups[c_].append((a,b_,s))

    def key(i,j):
        return (i,j) if i<j else (j,i)

    def emit(i,j,value):
        if i!=j:
            y[key(i,j)]+=value

    for group in groups:
        d=len(group)
        if d<2:
            continue
        if exact:
            factor=max(1,1024//(d+2))
            total=sum(s*x.get(key(i,j),0) for i,j,s in group)
            for i,j,s in group:
                emit(i,j,(factor*s*(total-s*x.get(key(i,j),0)))//32)
        else:
            factor=max(1,512//(d+4))
        for (i,j,s),(k,l,t) in itertools.combinations(group,2):
            if not exact and {i,j}&{k,l}:
                continue
            terms=[(i,k,j,l),(i,l,j,k)]
            if not exact:
                terms.append((i,j,k,l))
            for p,q,r,z in terms:
                emit(p,q,(s*t*factor*x.get(key(r,z),0))//(16 if exact else 32))
                emit(r,z,(s*t*factor*x.get(key(p,q),0))//(16 if exact else 32))
    return struct.pack(f"<{len(keys)}i",*y.values())


def prepare(n,m,seed,alias):
    clauses,q,v=fixture(n,m,seed,alias)
    flat=[t for row in clauses for t in row[:3]]+[row[3] for row in clauses]
    data=struct.pack(f"<{4*m}h",*flat)
    plain=struct.pack(f"<{len(v)}i",*v)
    desc=digest(struct.pack("<3I",n,m,seed)+data+plain+q)
    return clauses,data,q,plain,desc


def run(routines,n,m,seed,mode,orders,alias=False,verify=True):
    begin=time.perf_counter_ns()
    clauses,data,q,plain,desc=prepare(n,m,seed,alias)
    size=n*(n-1)//2
    exact=int(mode=="exact")
    if verify:
        values=[4*z[0] for z in struct.iter_unpack("<h",q)] if exact else [z[0] for z in struct.iter_unpack("<i",plain)]
        expected=oracle(n,clauses,values,exact)
    else:
        expected=None
    generation=time.perf_counter_ns()-begin
    guards=b"\xae"*32
    dest=(c.c_uint8*(size*4+64))()
    first=guards+b"\xb9"*(4*size)+guards
    repeat=max(1,min(80,30000//max(m*6+size,1))) if len(orders)>1 else 1
    clocks={k:[] for k in orders[0]}
    for k in orders[0]:
        require(routines[k][0](n,m,data)==1,"Setup")
    for order in orders:
        for k in order:
            c.memmove(dest,first,len(first))
            args=(n,exact,plain,q,c.byref(dest,32),repeat)
            start=time.perf_counter_ns()
            routines[k][1](*args)
            elapsed=time.perf_counter_ns()-start
            clocks[k].append(elapsed)
            raw=bytes(dest)
            require(raw[:32]==guards and raw[-32:]==guards,"Boundary")
            if expected is None:
                expected=raw[32:-32]
            require(raw[32:-32]==expected,"K2 product changed "+str((n,m,seed,k,mode)))
    return dict(n=n,m=m,seed=seed,mode=mode,alias=alias,values=size,input=desc,output=digest(expected),
                repeat=repeat,order=orders,clocks=clocks,generation=generation,oracle=verify)


def gains(rows):
    return {k:geometric_mean(median(a/b_ for a,b_ in zip(r["clocks"]["r2"],r["clocks"][k],strict=True))
                             for r in rows) for k in b.METHODS}


def choose(scores,layouts):
    threshold=0.95*max(scores.values())
    return min((k for k,v in scores.items() if v>=threshold),
               key=lambda k:(layouts[k]["static_bytes"],-scores[k],k))


def stats(rows,k):
    groups={}
    for mode in MODES:
        subset=[r for r in rows if r["mode"]==mode]
        ratios=[median(x/y for x,y in zip(r["clocks"]["r2"],r["clocks"][k],strict=True)) for r in subset]
        groups[mode]=dict(median=median(ratios),minimum=min(ratios),maximum=max(ratios),
                          wins=sum(x>1 for x in ratios),cases=len(ratios),largest=ratios[-1])
    return groups


def controls():
    for i in range(50):
        n=(1,2,3,4,6,11,15,31,32,63)[i%10]
        yield n,(0,2,5,17,35)[i//10],START+100+i,True
    for i in range(24):
        yield 17+i,73+2*i,START+150+i,False


def summary():
    layouts=json.loads((HERE/"phase_preflight.json").read_bytes())["layouts"]
    with ExitStack() as stack:
        routines,images={},{}
        compiled=time.perf_counter_ns()
        for k in NAMES:
            routines[k],images[k]=compile_host(stack,k)
        build_ns=time.perf_counter_ns()-compiled
        aggregate=hashlib.sha256()
        count=entries=0
        for n,m,seed,alias in controls():
            for mode in MODES:
                row=run(routines,n,m,seed,mode,[NAMES],alias)
                aggregate.update(bytes.fromhex(row["input"]+row["output"]))
                count+=1
                entries+=row["values"]
        tune=[]
        for i,(n,m) in enumerate(TRAIN):
            order=NAMES[i%5:]+NAMES[:i%5]
            for mode in MODES:
                tune.append(run(routines,n,m,START+i,mode,[order,order[::-1]]*2))
        scores=gains(tune)
        winner=choose(scores,layouts)
        held=[]
        for i,(n,m) in enumerate(FRESH):
            pair=("r2",winner) if i%2 else (winner,"r2")
            for mode in MODES:
                held.append(run(routines,n,m,START+200+i,mode,[pair,pair[::-1]]*4))
    pins=[Path(__file__),HERE/"phase_preflight.json",HERE/"native_math.py"]
    return dict(scope="Packed and dense K2 products with the original pivot lists. Native host timing only.",
                controls=dict(cases=count,words=entries,aggregate=aggregate.hexdigest()),images=images,build_ns=build_ns,
                tune=tune,scores=scores,winner=winner,held=held,summary=stats(held,winner),
                sources={p.name:digest(p.read_bytes()) for p in pins})


if __name__=="__main__":
    print(json.dumps(summary(),separators=(",",":"),sort_keys=True))
