"""Select a degree and multiplicity cutoff using both integer products.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: include pivot preparation in every measured four-product call
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: apply the signed pair product, steer the dirty-tape solver, restore and verify all primary words
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/multiplicity_search.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import ctypes as c
import hashlib
import json
from pathlib import Path
import random
import resource
from statistics import median,geometric_mean
import struct
from time import perf_counter_ns as now

import multiplicity_build as b
from multiplicity_build import products as p,z,digest,require,HERE,WINNER,ROUTES,read

NAMES=("r2",WINNER,*ROUTES)
SEED=0x4b438000
# variables, number of clauses, base triples sampled (0 for fresh triples), allow aliases
TRAIN=((17,76,0,False),(107,486,0,False),(517,2789,0,False),(64,512,241,False),
       (57,635,430,False),(22,620,76,True),(32,647,18,False),(17,512,40,False),(140,1250,200,False))
HOLD=((29,129,0,False),(318,1340,0,False),(520,3200,0,False),(84,311,148,False),
      (55,556,385,False),(35,722,98,True),(16,681,6,False),(85,1490,186,False),
      (5,3200,2,False))
REPEAT=4


def compile_products(stack):
    funcs,images={},{}
    for k in NAMES:
        if k in ROUTES:
            u=stack.enter_context(b.MathUnit(b.vectors(k)))
            funcs[k]=(u.function("setup",c.c_int,b.U32,b.U32,b.PTR),
                      u.function("product",None,b.U32,b.U32,b.PTR,b.PTR,b.PTR,b.U32))
            images[k]=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        else:
            funcs[k],images[k]=p.compile_host(stack,k)
    return funcs,images


def data_for(shape,seed):
    n,m,base,alias=shape
    rows,q,values=p.fixture(n,m,seed,alias)
    rng=random.Random(seed^0xc103)
    if base:
        triples=([t[:3] for t in rows[:base]] if n!=5 else [(0,1,2),(0,3,4)])
        for i in range(m):
            a=list(triples[i%base])
            rng.shuffle(a)
            rows[i]=(*a,rng.choice((-1,1)))
    flat=[v for r in rows for v in r[:3]]+[r[3] for r in rows]
    data=struct.pack(f"<{4*m}h",*flat)
    plain=struct.pack(f"<{len(values)}i",*values)
    return rows,data,plain,q,digest(struct.pack("<3I",n,m,seed)+data+plain+q)


def orders(keys,i):
    group=list(keys)
    idx=(i*5)%len(group)
    a=group[idx:]+group[:idx]
    j=len(a)//2
    b0=a[j:]+a[:j]
    return [a,a[::-1],b0,b0[::-1]]


def oracle(shape,source,exact):
    n,m,_,_=shape
    rows,data,plain,q,_=source
    if m>1500 and n<10:
        # A separate grouped Python implementation would duplicate the
        # optimization. Keep the exhaustive C revision-2 control here.
        return None
    x=[4*t[0] for t in struct.iter_unpack("<h",q)] if exact else [t[0] for t in struct.iter_unpack("<i",plain)]
    return p.oracle(n,rows,x,exact)


def trial(funcs,shape,seed,idx,keys):
    begin=now()
    n,m,_,_=shape
    src=data_for(shape,seed)
    _,data,v,q,desc=src
    schedule=orders(keys,idx)
    outputs=[oracle(shape,src,exact) for exact in (0,1)]
    generated=now()-begin
    size=2*n*(n-1)
    guard=b"\x93"*32
    buffer=(c.c_uint8*(size+64))()
    init=guard+b"\xaa"*size+guard
    tests=[]
    for exact,expected in enumerate(outputs):
        times={k:[] for k in keys}
        for order in schedule:
            for k in order:
                setup,calculate=funcs[k]
                c.memmove(buffer,init,len(init))
                args=(n,exact,v,q,c.byref(buffer,32),REPEAT)
                t=now()
                ok=setup(n,m,data)
                t1=now()
                require(ok==1,"No pivot table")
                calculate(*args)
                stop=now()
                times[k].append([t1-t,stop-t])
                result=bytes(buffer)
                require(result[:32]==guard==result[-32:],"Outside output")
                if expected is None:
                    require(k=="r2","Missing direct reference")
                    expected=result[32:-32]
                require(result[32:-32]==expected,"Bad grouping "+str((k,shape,exact,seed)))
        tests.append(dict(mode=p.MODES[exact],answer=digest(expected),oracle=outputs[exact] is not None,ns=times))
    return dict(shape=list(shape),seed=seed,packet=desc,generation_ns=generated,orders=schedule,tests=tests)


def score(rows,methods):
    def relative(k,v):
        return median(a[1]/b0[1] for a,b0 in zip(v["ns"][WINNER],v["ns"][k],strict=True))
    metrics={}
    for k in methods:
        ratios=[relative(k,t) for row in rows for t in row["tests"]]
        metrics[k]=dict(geomean=geometric_mean(ratios),per_case=ratios,
                        plain=geometric_mean(ratios[::2]),exact=geometric_mean(ratios[1::2]),
                        fresh=geometric_mean(ratios[:6]),clustered=geometric_mean(ratios[6:]))
    return metrics


def choose(rows):
    results=score(rows,ROUTES)
    return max(ROUTES,key=lambda k:results[k]["geomean"])


def run():
    start=now()
    with ExitStack() as stack:
        funcs,images=compile_products(stack)
        build=now()-start
        simple=hashlib.sha256()
        for n,m,seed,alias in p.controls():
            for mode in p.MODES:
                row=p.run(funcs,n,m,seed,mode,[NAMES],alias)
                simple.update(bytes.fromhex(row["input"]+row["output"]))
        require(simple.hexdigest()==read("phase_search")["controls"]["aggregate"],"Earlier controls")
        train=[trial(funcs,shape,SEED+i,i,NAMES) for i,shape in enumerate(TRAIN)]
        winner=choose(train)
        held=[]
        for i,shape in enumerate(HOLD):
            # Place the direct baseline first on the largest repeated
            # input, where the tuple-by-tuple Python oracle is omitted.
            idx=0 if i==len(HOLD)-1 else i
            held.append(trial(funcs,shape,SEED+100+i,idx,("r2",WINNER,winner)))
    pins=(Path(__file__),*(HERE/k for k in ("multiplicity_build.py","multiplicity_product.h",
            "phase_search.py","phase_search.json","basis_frontier.json")))
    return dict(winner=winner,images=images,setup_and_products=REPEAT,prior_controls=simple.hexdigest(),
                training=train,held=held,scores=score(train,ROUTES),stats=score(held,("r2",winner)),
                build_ns=build,elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={p.name:digest(p.read_bytes()) for p in pins})


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
