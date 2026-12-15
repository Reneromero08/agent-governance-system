"""Verify W561 solutions from the original bytes with a separate proof checker.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure verified computation including host setup and a new independent certificate check
BRANCH_STATUS: OPEN
OFF_MOONSHOT: an undecided search is never a solution
CARRIER: catalytic_tape
GEOMETRY: two occupied 4096-word buffers, two exact preimages and fresh expected-state reconstruction
TAPE-NATIVE LOOP: bind both inputs, execute a complete callback and check all tape words and the proof
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/verified_cnf.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import ctypes as c
import hashlib
import json
from pathlib import Path
import struct
import tracemalloc

import check_flip as controls
import flip_search as search
from flip_search import cases,clock,op,require,HERE,digest,MathUnit,U32,PTR
from check_flip import CHOICE,SEARCH
import seal


class Prepared(op.Call):
    def __init__(self,pkt,checker):
        seed,=struct.unpack_from("<I",pkt,56)
        self.t,self.d=checker.tapes(seed)
        self.primary,self.diagnostic=bytes(self.t),bytes(self.d)
        self.pkt=pkt
        self.data=(op.U8*len(pkt)).from_buffer_copy(pkt)
        self.bind=b"".join(hashlib.sha256(p).digest() for p in (self.primary,pkt,b"abc"))
        self.out=(op.U8*8192)()
        self.count=U32()
        self.args=(self.t,self.d,self.data,len(pkt),self.bind,self.out,len(self.out),c.byref(self.count))


TOP=("opcode op_name blind_zero_hints mb_magic_ok sha_abc initrd_bytes initrd_sha256 holo_json_sha256 "
     "tape_bytes sha_tape_before sha_tape_after tape_restored_exact dirty_cells_used semantic_sha256 "
     "diagnostic_tape_change_detected n_vars n_clauses xor_auto_extracted residual_clauses "
     "pure_probsat hybrid_gf2_probsat").split()
HYBRID=("rank parity_unsat contra_row full_cnf_unsat verdict witness_words contradiction_rows flips sol_w0").split()


def uint(x,width=32):
    return type(x) is int and 0<=x<(1<<width)


def proof(h,count,m):
    witness,rows,value=h["witness_words"],h["contradiction_rows"],h["full_cnf_unsat"]
    status=h["verdict"]
    require(type(witness) is list and type(rows) is list and h["parity_unsat"] is (status=="UNSAT"),"Proof type")
    if status=="UNSAT":
        require(value is None and not witness and 0<len(rows)<=count<=220 and h["rank"]<=h["contra_row"]<count
                and h["flips"]==h["sol_w0"]==0,"Contradiction shape")
        require(all(type(r) is list and len(r)==4 and all(uint(v,8) for v in r) for r in rows),"Proof bounds")
        return 2,bytes(v for row in rows for v in row)
    require(not rows and uint(value) and h["contra_row"]==0,"Unexpected contradiction")
    if status=="SAT":
        require(value==0 and 0<len(witness)<=8 and h["sol_w0"]==witness[0] and all(map(uint,witness)),
                "Witness shape")
        return 1,struct.pack("<"+"I"*len(witness),*witness)
    require(status=="UNKNOWN" and 0<value<=m and not witness,"Undecided shape")
    return 3,b""


class Checker:
    def __init__(self,stack):
        unit=stack.enter_context(MathUnit((HERE/"cnf_certificate.c").read_text()))
        self._init=unit.function("cert_tapes",None,U32,PTR,PTR)
        self._check=unit.function("cert_check",c.c_int,c.c_char_p,U32,U32,c.c_char_p,U32,PTR)
        self.image=dict(source=unit.source_sha256,assembly=unit.assembly_sha256,
                        workspace=unit.function("cert_space",U32)())

    def tapes(self,seed):
        primary,diag=(U32*4096)(),(U32*4096)()
        self._init(seed,primary,diag)
        return primary,diag

    def certificate(self,payload,code,encoded):
        out=(U32*3)()
        require(len(payload)<=6164 and len(encoded)<=880 and code in (1,2,3),"Length or code")
        require(self._check(payload,len(payload),code,encoded,len(encoded),out)==1,"Bad CNF certificate")
        return tuple(out)

    def verify(self,pkt,wire):
        require(84<=len(pkt)<=6228 and len(wire)<=8192,"Length")
        magic,v,code,flags,size,tag,seed,z=struct.unpack_from("<8s4I32s2I",pkt)
        require(magic==b"HOLO140\0" and v==flags==1 and code==56 and not z and size==len(pkt)-64,"Packet")
        require(wire.startswith(b"QEMU_JSON_BEGIN\n") and wire.endswith(b"\nQEMU_JSON_END\n"),"Frame")
        d=json.loads(wire.splitlines()[1])
        require(type(d) is dict and list(d)==TOP and seal.frame(d)==wire,"Envelope")
        h,pure=d["hybrid_gf2_probsat"],d["pure_probsat"]
        require(type(h) is dict and list(h)==HYBRID and type(pure) is dict and list(pure)==["best_unsat","flips"],
                "Unexpected fields")
        require(all(uint(d[k]) for k in ("opcode","tape_bytes","initrd_bytes","n_vars","n_clauses",
                    "xor_auto_extracted","residual_clauses","dirty_cells_used")) and
                all(uint(h[k]) for k in ("rank","contra_row","flips","sol_w0")) and all(map(uint,pure.values())),
                "Numeric types")
        expected=digest(self.tapes(seed)[0])
        require(d["opcode"]==56 and d["op_name"]=="HOLO_WALL4_GF2_PROBSAT" and d["blind_zero_hints"] is True
                and d["mb_magic_ok"] is True and d["tape_restored_exact"] is True and d["tape_bytes"]==16384
                and d["diagnostic_tape_change_detected"] is True and d["sha_abc"]==seal.ABC
                and d["initrd_sha256"]==digest(pkt) and d["initrd_bytes"]==len(pkt)
                and d["holo_json_sha256"]==tag.hex() and d["sha_tape_before"]==d["sha_tape_after"]==expected,
                "Wrong binding")
        payload=pkt[64:]
        _,instance,n,m,limit=struct.unpack_from("<5I",payload)
        count=d["xor_auto_extracted"]
        require(n==d["n_vars"] and m==d["n_clauses"] and 9*count==d["dirty_cells_used"]
                and pure["flips"]<=min(limit,1500) and h["flips"]<=limit and pure["best_unsat"]<=m,"Counters")
        verdict,body=proof(h,count,m)
        require(self.certificate(payload,verdict,body)==(count,h["rank"],d["residual_clauses"]),"Wrong GF(2) data")
        encoded=struct.pack("<8I",n,m,count,h["rank"],int(h["parity_unsat"]),
                            m if verdict==2 else h["full_cnf_unsat"],pure["best_unsat"],instance)
        require(digest(hashlib.sha256(payload).digest()+encoded)==d["semantic_sha256"],"Semantic digest")
        return dict(status=h["verdict"],rows=count,rank=h["rank"],pure=pure["flips"],hybrid=h["flips"])


def refused(fn,*args):
    try:
        fn(*args)
    except ValueError as e:
        return str(e)
    raise AssertionError("Uncaught mutation")


def tamper(check,pkt,wire):
    rejected={}
    for field in ("proof","append","empty","noninteger","range","shape","header","clock","rank",
                  "residual","count","status","missing","semantic","restored","extra","type","tape"):
        d=json.loads(wire.splitlines()[1])
        h=d["hybrid_gf2_probsat"]
        w,r=h["witness_words"],h["contradiction_rows"]
        proofdata=w or r
        if field=="proof":
            if w:
                w[1]^=1
            else:
                r[0][3]^=1
        elif field=="append":
            proofdata.append(proofdata[0])
        elif field=="empty":
            proofdata.clear()
        elif field=="noninteger":
            proofdata[0]=False
        elif field=="range":
            if w:
                w[0]+=1<<32
            else:
                r[0][0]+=256
        elif field=="shape":
            if r:
                r.reverse()
            else:
                w[-1]|=1<<31
        elif field=="header":
            d["initrd_sha256"]="0"*64
        elif field=="clock":
            h["flips"]=6001
        elif field=="rank":
            h["rank"]-=1
        elif field=="residual":
            d["residual_clauses"]+=1
        elif field=="count":
            d["xor_auto_extracted"]+=1
        elif field=="status":
            h["verdict"]="UNKNOWN"
        elif field=="missing":
            d.pop("semantic_sha256")
        elif field=="semantic":
            d["semantic_sha256"]="ff"*32
        elif field=="restored":
            d["tape_restored_exact"]=False
        elif field=="extra":
            d["extra"]=0
        elif field=="type":
            h["flips"]=True
        elif field=="tape":
            d["tape_bytes"]-=1
        rejected[field]=refused(check.verify,pkt,seal.frame(d))
    return rejected


def validate(fn,check):
    malicious={}
    totals=dict(SAT=0,UNSAT=0,UNKNOWN=0)
    chain=hashlib.sha256()
    for i,(tag,body) in enumerate(controls.edges()):
        pkt=op.packet(56,body,0x56ef0000+i,tag)
        job=Prepared(pkt,check)
        orig=op.Call(pkt)
        require((job.primary,job.diagnostic,job.bind)==(orig.primary,orig.diagnostic,orig.bind),"LCG error")
        out,_=job.invoke(fn,True)
        answer=check.verify(pkt,out)
        require(answer==cases.verify(pkt,out),"Verifier disagreement")
        totals[answer["status"]]+=1
        chain.update(hashlib.sha256(pkt).digest()+hashlib.sha256(out).digest())
    for tag,pkt,ok,sha in cases.published():
        out,_=Prepared(pkt,check).invoke(fn,ok)
        require(digest(out)==sha,"Changed boot control")
        if ok:
            require(check.verify(pkt,out)==cases.verify(pkt,out),"Boot disagreement")
            if not tag.endswith("_B"):
                malicious[tag]=tamper(check,pkt,out)
        else:
            refused(check.verify,pkt,out)
    bad=sum(bool(refused(check.certificate,p,3,b"")) for p in controls.invalid())
    require(sum(totals.values())==397 and bad==18 and len(malicious)==2,"Test panel change")
    return dict(answers=totals,malformed=bad,tamper=malicious,trace=chain.hexdigest())


def trial(functions,check,profile,seed,i):
    begin=clock()
    pkt=op.packet(56,cases.fixture(seed,profile),seed^0x7a5619,profile+str(seed))
    generate=clock()-begin
    pair=("r2",CHOICE)
    if (i^(i//2))&1:
        pair=pair[::-1]
    orders=[pair,pair[::-1],pair,pair[::-1]]
    costs={k:dict(kernel=[],prepare=[],verify=[],total=[]) for k in pair}
    truth=None
    for order in orders:
        for k in order:
            begin=clock()
            job=Prepared(pkt,check)
            ready=clock()
            raw,elapsed=job.invoke(functions[k],True)
            invoked=clock()
            result=check.verify(pkt,raw)
            end=clock()
            if truth is None:
                truth=raw
            require(raw==truth,"Changed answer")
            cost=costs[k]
            cost["kernel"].append(elapsed)
            cost["prepare"].append(ready-begin)
            cost["verify"].append(end-invoked)
            cost["total"].append(end-begin)
            del job
    require(cases.verify(pkt,truth)==result,"Independent check")
    return dict(packet=digest(pkt),reply=digest(truth),profile=profile,seed=seed,answer=result,generate=generate,
                input_bytes=len(pkt),output_bytes=len(truth),order=orders,cost=costs)


def peaks(fn,check):
    peaks={}
    for tag,pkt,ok,_ in cases.published():
        if not ok or tag.endswith("_B"):
            continue
        tracemalloc.start()
        try:
            job=Prepared(pkt,check)
            out,_=job.invoke(fn,True)
            check.verify(pkt,out)
            peaks[tag]=tracemalloc.get_traced_memory()[1]
            del job
        finally:
            tracemalloc.stop()
    return peaks


def run():
    require(__debug__,"Do not run under -O")
    with ExitStack() as stack:
        start=clock()
        check=Checker(stack)
        checker_ns=clock()-start
        functions,build_ns={},{}
        for k in ("r2",CHOICE):
            begin=clock()
            functions[k],_,image=search.compile_host(stack,k)
            build_ns[k]=clock()-begin
            require(all(SEARCH["images"][k][key]==val for key,val in image.items()),"Compiler image drift")
        checks=validate(functions[CHOICE],check)
        held=[trial(functions,check,p,0x56f27000+i,i) for i,p in enumerate(search.MAIN)]
        stress=[trial(functions,check,p,0x56f38000+i,i) for i,p in enumerate(search.OTHER)]
        traced=peaks(functions[CHOICE],check)
    pins=(Path(__file__),HERE/"cnf_certificate.c",HERE/"flip_search.json",HERE/"check_flip.py",
          HERE/"check_flip.json",HERE/"flip_preflight.json")
    return dict(scope="Matched native OP56 with independent certificate checking. No guest or serial timing.",
                method=CHOICE,checker=check.image,checks=checks,build_ns=build_ns,checker_ns=checker_ns,
                matched=held,stress=stress,summary=search.summarize(held,CHOICE),extra=search.summarize(stress,CHOICE),
                peak_traced_bytes=traced,sources={p.name:digest(p.read_bytes()) for p in pins})


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
