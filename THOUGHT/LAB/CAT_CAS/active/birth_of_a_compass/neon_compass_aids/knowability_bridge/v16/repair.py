"""Bounded postprocessing and independent proof checks for expanded OP11.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: improve witness yield while distinguishing proof, search failure and corrupted answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: explicit assignments and short contradictions
CARRIER: catalytic_tape
GEOMETRY: original solver tape outputs are sealed before clean pivot workspace reuse
TAPE-NATIVE LOOP: preserve the completed tape closure, alter only the witness and independently check the proof
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_repair.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

import ctypes as c
import itertools
import json
import struct
from time import perf_counter_ns as now

import check_sparse_solver as solver
from check_sparse_solver import p,np,HERE,require,digest
from power_pairs import PTR,U32

PRIOR=json.loads((HERE/"check_sparse_solver.json").read_bytes())
LEVELS=(0,2,4,8,12,16)
LIMIT=4096
STATUS=("UNKNOWN","SAT","UNSAT")


def source():
    return p.source()+"\n"+(HERE/"sparse_repair.h").read_text()


def build(stack):
    code=source()
    p.ritz.compile_unit(code)
    unit=stack.enter_context(p.MathUnit(code))
    fn=unit.function("sp_certify",c.c_int,U32,U32,PTR,U32,PTR,U32,PTR,PTR,U32,U32)
    return fn,dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


def check_cube(rows,ids):
    require(len(ids)==8 and len(set(ids))==8 and all(type(i) is int and 0<=i<len(rows) for i in ids),
            "Clause references")
    normalized=[tuple(sorted(map(int,rows[i]),key=abs)) for i in ids]
    shape=tuple(map(abs,normalized[0]))
    require(len(set(shape))==3 and all(tuple(map(abs,t))==shape for t in normalized) and
            len(set(normalized))==8,"Sign coverage")


def verify(n,rows,old,new,rc,out,depth,nodes):
    require(0<=rc<=2 and len(out)==12 and 0<=out[2]<=nodes,"Search status")
    before=solver.recount(n,rows,old)
    after=solver.recount(n,rows,new)
    dist=sum((a^b).bit_count() for a,b in zip(old,new,strict=True))
    require([before,after]==list(out[:2]) and dist==out[3] and dist<=depth,"Reported scores")
    if rc==2:
        check_cube(rows,out[4:])
    else:
        require(not any(out[4:]),"Unbound certificate")
    require((rc==1)==(after==0) and (rc==1 or new==old),"Unverified assignment")
    return STATUS[rc]


def run(fn,n,rows,packed,depth,nodes=LIMIT):
    require(rows.dtype==np.int16 and rows.shape==(len(rows),3) and rows.flags.c_contiguous
            and len(packed)==(n+7)//8 and 3<=n<=32767 and len(rows)<=65536,"Input shape")
    start=now()
    size=2*n+1+9*len(rows)
    work=p.Guard(4*size)
    w=p.Guard(n)
    words=np.ctypeslib.as_array((c.c_int8*n).from_address(w.addr))
    words[:]=np.unpackbits(np.frombuffer(packed,dtype=np.uint8),bitorder="little")[:n].astype(np.int8)*2-1
    out=(U32*12)()
    prior=digest(rows.tobytes())
    begin=now()
    rc=fn(n,len(rows),rows.ctypes.data,rows.nbytes,work.addr,size,w.addr,out,depth,nodes)
    end=now()
    w.verify()
    work.verify()
    require(prior==digest(rows.tobytes()) and np.all(np.abs(words)==1),"Input or assignment")
    new=np.packbits(words>0,bitorder="little").tobytes()
    label=verify(n,rows,packed,new,rc,list(out),depth,nodes)
    stop=now()
    return dict(status=label,score=out[1],nodes=out[2],flips=out[3],witness=new.hex(),certificate=list(out[4:]) if rc==2 else [],
                ns=dict(setup=begin-start,compute=end-begin,check=stop-end,all=stop-start))


def apply(fn,r,depth):
    n,m=r["n"],r["m"]
    rows=solver.problem(n,m,r["seed"],r["kind"])
    require(digest(struct.pack("<3I",n,m,r["seed"])+rows.tobytes())==r["input"],"Prior fixture changed")
    return run(fn,n,rows,bytes.fromhex(r["witness"]),depth)


def challenge(fn):
    # Every subset of the eight signs at every initial assignment.
    signed=np.array(list(itertools.product((-1,1),repeat=3)),dtype=np.int16)*np.array([1,2,3],dtype=np.int16)
    counts={k:0 for k in STATUS}
    for mask in range(256):
        rows=signed[[bool((mask>>i)&1) for i in range(8)]]
        for start in range(8):
            r=run(fn,3,rows,bytes([start]),3)
            require(r["status"]==("UNSAT" if mask==255 else "SAT"),"Truth table")
            counts[r["status"]]+=1
    # Removing any cube-clause index or repeating one invalidates the proof.
    permuted=signed.copy()
    for i in range(8):
        permuted[i]=np.roll(permuted[i],i%3)
    proof=run(fn,3,permuted,b"\x03",3)
    require(proof["status"]=="UNSAT","Unordered cube")
    rejects=0
    for ids in ([],list(range(7)),[0]*8,[*range(7),8],[-1,*range(7)]):
        try:
            check_cube(permuted,ids)
        except ValueError:
            rejects+=1
    for change in ([-1,-2,-3],[-1,-2,4]):
        altered=permuted.copy()
        altered[-1]=change
        try:
            check_cube(altered,proof["certificate"])
        except ValueError:
            rejects+=1
    require(rejects==7,"Altered proof accepted")
    # Each of four disjunctions on x,y has its own auxiliary variable.
    # This is inconsistent, but has no complete sign cube over one triple.
    data=np.array([(a,2*b,t*(i+3)) for i,(a,b) in enumerate(itertools.product((-1,1),repeat=2))
                   for t in (-1,1)],dtype=np.int16)
    require(min(solver.recount(6,data,bytes([j])) for j in range(64))>0,"Inconsistent fixture")
    misses=[]
    for cap in (0,1,2,7,4096):
        item=run(fn,6,data,b"\x16",6,cap)
        require(item["status"]=="UNKNOWN" and item["witness"]=="16","False proof")
        misses.append(item["nodes"])
    # Malformed solver state and out-of-contract budgets.
    n=6
    words=(U32*100)()
    out=(U32*12)()
    v=(c.c_int8*n)(0,1,1,1,1,1)
    refusals=[fn(n,len(data),data.ctypes.data,data.nbytes,words,w,v,out,d,z)
              for w,d,z in ((100,4,1),(40,4,1),(100,17,1),(100,4,16385))]
    require(refusals==[-2,-1,-1,-1],"Budget checks")
    return dict(tables=counts,invalid_certificates=rejects,cutoffs=misses,refusals=refusals)


def choose(table):
    return min(LEVELS,key=lambda d:(sum(v["status"]=="UNKNOWN" for v in table[str(d)]),d))
