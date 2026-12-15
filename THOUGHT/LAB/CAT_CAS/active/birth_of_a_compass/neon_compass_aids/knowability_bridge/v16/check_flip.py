"""Falsification suite for incremental OP56 scoring and catalytic word readback.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve walk equivalence, proof validity and exact refusal semantics
BRANCH_STATUS: OPEN
OFF_MOONSHOT: W561 finite domain
CARRIER: catalytic_tape
GEOMETRY: one occupied word at a time, two complete host preimages
TAPE-NATIVE LOOP: reject missing injection, wrong readback or omitted inverse and check both arrays
REPRO: repository Python -B -W error v16/check_flip.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import hashlib
import itertools
import json
from pathlib import Path
import random
import struct

from flip_search import compile_host,observe,op,cases,build,require,HERE,digest
import seal

SEARCH=json.loads((HERE/"flip_search.json").read_bytes())
CHOICE=SEARCH["choice"]


def overflow(seed,steps):
    chain=[(j,j+1,180+j%76,m) for j in range(180) for m in (1,2,4,7)]
    rows=chain+[(108,108,108,k) for _ in range(400) for k in (0,7)]
    return cases.raw(seed,256,rows,steps)


def edges():
    for subset in range(1,256):
        rows=[(0,1,2,m) for m in range(8) if subset>>m&1]
        yield f"subset{subset}",cases.raw(91+subset,3,rows,7)
    for i,vs in enumerate(itertools.product(range(3),repeat=3)):
        rows=[(*vs,j) for j in range(8)]
        yield f"alias{i}",cases.raw(99+i,3,rows,11)
    rows=[(*triple,m) for triple in itertools.combinations(range(4),3) for m in (1,2,4,7)]
    for n in (4,5,15,16,17,23,32,33,63,64,128,255,256):
        yield f"forced{n}",cases.raw(n**2,n,rows+[(0,0,0,0)],31)
    yield "exact4096",cases.raw(213,12,[(0,0,0,0),(0,0,0,7)],1)
    yield "restart6000",cases.raw(990,128,[(1,1,1,0),(1,1,1,7)],6000)
    yield "index_overflow",overflow(991,64)
    yield "saturated",cases.raw(888,256,[(12,12,12,0),(12,12,12,7)]*768,65)
    yield "over220",cases.raw(500,256,[(*t,m) for t in
        itertools.islice(itertools.combinations(range(32),3),300) for m in (1,2,4,7)],31)
    group=list(itertools.islice(itertools.combinations(range(220),3),219))
    yield "double_at_cap",cases.raw(115,256,[(*t,m) for t in group for m in (1,2,4,7)]
                                    +[(253,254,255,k) for k in range(8)],11)
    for i in range(96):
        rng=random.Random(0x56f000+i)
        n=rng.choice((3,4,6,8,14,31,32,33,64,127,128,129,255,256))
        records=[]
        for _ in range(rng.randint(1,22)):
            triple=rng.choices(range(n),k=3)
            masks=rng.sample(range(8),rng.randint(1,8))
            for mask in masks:
                records.append((*triple,mask))
        rng.shuffle(records)
        yield f"random{i}",cases.raw(rng.getrandbits(32),n,records,rng.randint(1,27))


def invalid():
    pkt=cases.raw(123,256,[(0,1,2,1)],1)
    yield b""
    yield pkt[:19]
    yield pkt[:-1]
    yield pkt+b"\0"
    for offset,word in ((0,0),(8,2),(8,257),(12,0),(12,1537),(12,0xffffffff),(16,0),(16,6001),(16,0xffffffff)):
        yield pkt[:offset]+struct.pack("<I",word)+pkt[offset+4:]
    for c in ((4,0,0,0),(0,4,0,0),(0,0,4,0),(0,0,0,8),(0,0,0,255)):
        yield cases.raw(92,4,[c],1)


def brute(payload,status):
    _,_,n,_,_=struct.unpack_from("<5I",payload)
    if n>12:
        return "skipped"
    clauses=list(struct.iter_unpack("4B",payload[20:]))
    solved=any(all(((x>>a)^m)&1 or ((x>>b)^(m>>1))&1 or ((x>>c)^(m>>2))&1
                   for a,b,c,m in clauses) for x in range(1<<n))
    require(status=="UNKNOWN" or solved==(status=="SAT"),"Truth table disagreement")
    return "sat" if solved else "unsat"


def arbitrary(pkt):
    call=op.Call(pkt)
    call.primary=hashlib.shake_256(b"primary"+pkt).digest(16384)
    call.diagnostic=hashlib.shake_256(b"diagnostic"+pkt).digest(16384)
    for mem,data in ((call.t,call.primary),(call.d,call.diagnostic)):
        mem[:]=struct.unpack("<4096I",data)
    call.bind=hashlib.sha256(call.primary).digest()+call.bind[32:]
    call.args=(*call.args[:4],call.bind,*call.args[5:])
    return call


def tamper(fn):
    attempts={}
    for tag,pkt,ok,_ in cases.published():
        if not ok or tag.endswith("_B"):
            continue
        src=json.loads(op.Call(pkt).invoke(fn,True)[0].splitlines()[1])
        edits=["rank","verdict","header","digest","restored","proof","proof_append","proof_empty"]
        for field in edits:
            d=json.loads(json.dumps(src))
            h=d["hybrid_gf2_probsat"]
            if field=="rank":
                h["rank"]-=1
            elif field=="verdict":
                h["verdict"]="UNKNOWN"
            elif field=="header":
                d["initrd_sha256"]="00"*32
            elif field=="digest":
                d["semantic_sha256"]="00"*32
            elif field=="restored":
                d["tape_restored_exact"]=False
            else:
                v=h["witness_words"] or h["contradiction_rows"]
                if field=="proof_empty":
                    v.clear()
                elif field=="proof_append":
                    v.append(v[0])
                elif h["witness_words"]:
                    v[1]^=1
                else:
                    v[0][3]^=1
            try:
                cases.verify(pkt,seal.frame(d))
            except ValueError as exc:
                attempts[tag+"_"+field]=str(exc)
            else:
                raise AssertionError("Undetected mutation "+field)
    return attempts


def run():
    with ExitStack() as group:
        routines={}
        for method in ("r2",*build.METHODS):
            fn,read,stats=compile_host(group,method,True)
            routines[method]=(fn,read)
            if "instrumented" in SEARCH["images"][method]:
                require(SEARCH["images"][method]["instrumented"]==stats,"Instrumentation drift")
        direct,_,normal=compile_host(group,CHOICE)
        require(normal["assembly"]==SEARCH["images"][CHOICE]["assembly"],"Winner drift")
        out=hashlib.sha256()
        samples={}
        counts=dict(SAT=0,UNSAT=0,UNKNOWN=0)
        truth=dict(sat=0,unsat=0,skipped=0)
        total=0
        for name,payload in edges():
            pkt=op.packet(56,payload,0x56ee12,name)
            a=observe(routines["r2"],pkt)
            for variant in build.METHODS:
                b=observe(routines[variant],pkt)
                require(a[:3]==b[:3],"State mismatch "+variant+" "+name)
                if variant==CHOICE:
                    mode=b[3]
            report=cases.verify(pkt,a[0])
            truth[brute(payload,report["status"])]+=1
            counts[report["status"]]+=1
            total+=a[2]
            out.update(hashlib.sha256(pkt).digest()+hashlib.sha256(a[0]).digest()+bytes.fromhex(a[1]))
            if name in ("exact4096","restart6000","index_overflow","double_at_cap","over220","saturated","forced23"):
                samples[name]=dict(**report,index=mode,trace=a[1],steps=a[2])
                raw=arbitrary(pkt).invoke(direct,True)[0]
                changed=json.loads(raw.splitlines()[1])
                original=json.loads(a[0].splitlines()[1])
                require(changed["tape_restored_exact"] and changed["diagnostic_tape_change_detected"]
                        and changed["sha_tape_before"]==changed["sha_tape_after"],"Unseeded closure")
                for field in ("sha_tape_before","sha_tape_after"):
                    changed[field]=original[field]
                require(changed==original,"Answer depends on dirty input")
        require(samples["index_overflow"]["index"]==2 and samples["restart6000"]["hybrid"]==6000
                and samples["exact4096"]["steps"]==4098 and samples["double_at_cap"]["rows"]==220
                and samples["over220"]["rows"]==220,"Boundary controls")
        refused=0
        for payload in invalid():
            pkt=op.packet(56,payload,111,"bad")
            golden=observe(routines["r2"],pkt,False)
            for variant in build.METHODS:
                require(observe(routines[variant],pkt,False)==golden,"Refusal drift")
            refused+=1
        faults={}
        payload=cases.fixture(0x560333,"parity")
        pkt=op.packet(56,payload,9,"fault")
        for name in ("inject","inverse","read"):
            fn,_,image=compile_host(group,CHOICE,fault=name)
            for job in (op.Call(pkt),arbitrary(pkt)):
                answer=job.invoke(fn,False)[0]
                msg=json.loads(answer.splitlines()[1])
                require(msg["rejected"] is True and msg["reject_reason"]=="transition_check_failed"
                        and msg["tape_restored_exact"] is True,"Failed recovery")
            faults[name]=image
        return dict(scope="Native only. Counterexample and finite equivalence tests.",
                    positive=sum(counts.values()),statuses=counts,truth_tables=truth,transitions=total,
                    trace_and_reply_aggregate=out.hexdigest(),controls=samples,malformed=refused,
                    tampered=tamper(direct),faults=faults,sources={p.name:digest(p.read_bytes())
                        for p in (Path(__file__),HERE/"flip_search.json")})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,indent=2))
