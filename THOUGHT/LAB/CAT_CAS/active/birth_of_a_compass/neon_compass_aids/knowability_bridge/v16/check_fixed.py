"""Challenge the F611 callback, including stale state, all guard masks and failed suffixes.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: identify false acceptances of partial solutions or changed result bytes
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: two occupied arrays and a single immutable model per packet
TAPE-NATIVE LOOP: validate every result against the reconstructed leaf and both original preimages
REPRO: repository Python -B -W error v16/check_fixed.py
HARDWARE DEPENDENCY: x86-64 Linux, GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import json
from pathlib import Path
import struct

import fixed_wire as wire
import native_op57 as op
from fixed_search import compile_native, Queue, HERE, digest
from reversible import require


def changed(data,index,replace=None):
    draft=bytearray(data)
    if replace is None:
        draft[index]^=1
    else:
        draft[index:index+len(replace)]=replace
    return bytes(draft)


def expect_refusal(fn,*args):
    try:
        fn(*args)
    except ValueError as exc:
        return str(exc)
    raise AssertionError("Accepted a negative control")


def patterned(bits,seed,n=8):
    # A dense unit shift walks e0, e1, e2, e3, e4. Delete each requested
    # column in the proposal. Feeding back a proposal would destroy this walk.
    weights=[0]*2432
    for i in range(4):
        weights[(i+1)*32+i]=4096
        weights[2048+32*i+i]=4096
        if not bits & (1<<i):
            weights[2240+6*(i+1)+i]=4096
    model=struct.pack("<2432h",*weights)
    h=wire.seal.digest(model[:2048])
    jobs=[]
    for i,job in enumerate(wire.jobs(wire.fixture(seed,n))):
        v=(1,-1,4096,-4096,32767,-32768,2047,-2049)[i%8]
        jobs.append(job[:16]+model+struct.pack("<32h",v,*([0]*31))+job[4944:5952]+h)
    return wire.pack(jobs,seed,f"shift-{bits}-{seed}")


def pivoted(seed,n):
    # Reversible row additions mix the RHS too. Force a zero first pivot
    # with a nonzero value directly below it to exercise row exchanges.
    p=wire.seal.PRIME
    jobs=[]
    for i,job in enumerate(wire.jobs(wire.fixture(seed,n))):
        a=struct.unpack_from("<64H",job,5792)
        b=struct.unpack_from("<8H",job,5920)
        rows=[[*a[8*r:8*r+8],b[r]] for r in range(8)]
        for k in range(48):
            r,s=k%8,(k+3+k//8)%8
            if s==r:
                s=(s+1)%8
            c=(seed+i+k*197)%p
            rows[r]=[(u+c*v)%p for u,v in zip(rows[r],rows[s],strict=True)]
        who=next(r for r in range(8) if rows[r][0]%p)
        rows[1],rows[who]=rows[who],rows[1]
        c=rows[0][0]*pow(rows[1][0],-1,p)%p
        rows[0]=[(u-c*v)%p for u,v in zip(rows[0],rows[1],strict=True)]
        matrix=[v for row in rows for v in row[:8]]
        jobs.append(job[:5792]+struct.pack("<72H",*matrix,*(r[8] for r in rows))+job[5936:])
    return wire.pack(jobs,seed,f"pivot-{seed}")


def malformed(pkt):
    offset=64+wire.HEAD
    n,seed,_=wire.parse(pkt)
    last=offset+wire.STRIDE*(n-1)
    for name,i,v,done in (("magic",64,0,0),("empty",68,0,0),("oversize",68,wire.MAX_JOBS+1,0),
                          ("seed",72,seed^1,0),("short_count",68,n-1,0),("first_rank",offset,5,0),
                          ("middle_rank",offset+wire.STRIDE,0,1),("late_rank",last,0,n-1),
                          ("late_threshold",last+4,4097,n-1),("late_poison",last+8,8,n-1)):
        yield name,changed(pkt,i,struct.pack("<I",v)),done
    yield "commitment",changed(pkt,4940),0
    yield "singular",changed(pkt,last+924,bytes(128)),n-1
    yield "bad_replacement",changed(changed(pkt,last+8,bytes(4)),last+1068),n-1
    yield "extra",pkt+b"\0",0
    yield "missing",pkt[:-1],0


def check_frame(pkt,frame,verify):
    n,_,_=wire.parse(pkt)
    require(n>=2 and frame[4:53]!=frame[53:102],"Need distinct witnesses")
    wrong={"header":changed(frame,0),"short":frame[:-1],"extra":frame+b"\0",
           "reordered":frame[:4]+frame[53:102]+frame[4:53]+frame[102:],
           "duplicate":frame[:53]+frame[4:53]+frame[102:],"seal":changed(frame,-1),
           "last_mask":changed(frame,-81),"last_witness":changed(frame,-80),
           "noncanonical":changed(frame,5,b"\xff\xff"),"last_sequence":changed(frame,-33)}
    reasons={name:expect_refusal(verify,pkt,bad) for name,bad in wrong.items()}
    for i in (0,8,12,16,20,24,56,60,64,68,72,76,4940,64+wire.HEAD+16):
        reasons["packet_"+str(i)]=expect_refusal(verify,changed(pkt,i),frame)
    return reasons


def main():
    search=json.loads((HERE/"fixed_search.json").read_bytes())
    positive,negative,inj={},{},{}
    with ExitStack() as stack:
        impl={}
        for tag in ("both","r2","control"):
            impl[tag],image=compile_native(stack,tag)
            require(image=={k:v for k,v in search["images"][tag].items() if k!="guest_input_sha256"},
                    "Native compiler input drift")

        def compare(name,pkt,expected=None):
            q=Queue(pkt)
            good,_=q.invoke(impl["both"],True)
            plain,_=q.invoke(impl["control"],True)
            old,_=q.invoke(impl["r2"],True)
            require(plain==good,"Different unoptimized transcript")
            report=wire.verify(pkt,good,revision2=old)
            if expected is not None:
                require(report["masks"][expected]==report["count"],"Wrong mask")
            positive[name]=dict(packet=digest(pkt),frame=digest(good),**report)
            return good

        def reject(name,pkt,done,q=None,fn=None):
            out,_=(q or Queue(pkt)).invoke(fn or impl["both"],False)
            require(len(out)==8+49*done and out.startswith(b"C611") and out.endswith(b"FAIL"),name)
            reason=expect_refusal(wire.verify,pkt,out)
            negative[name]=dict(completed_prefix=done,rejected_by=reason,frame=digest(out))
            return out

        for bits in range(16):
            compare(f"mask_{bits}",patterned(bits,0xffff0000+bits),bits)
        for name,raw,ok in op.focused():
            pkt=wire.pack([raw[64:]]*2,151,name)
            if ok:
                compare(name,pkt,{"B_True":15,"coupled":9}.get(name))
            else:
                reject(name,pkt,0)
        pkt=pivoted(0x617ac,19)
        compare("dense_pivots",pkt)
        pkt=pivoted(0x618bc,4)
        baseline=compare("prefix",pkt)
        replies=check_frame(pkt,baseline,wire.verify)
        for name,bad,done in malformed(pkt):
            reject(name,bad,done)
        for tape,idx in (("t",0),("d",57),("t",3999),("d",4000),("t",4095),("d",4095)):
            q=Queue(pkt)
            getattr(q,tape)[idx]^=1
            q.primary,q.diagnostic=bytes(q.t),bytes(q.d)
            reject("admission_"+tape+str(idx),pkt,0,q=q)
        job=next(wire.jobs(pkt))
        replies["mixed_model"]=expect_refusal(wire.pack,[job,changed(job,2064)],151,"mixed")
        for defect in ("dirty","diagnostic","missing","duplicate","feedback"):
            fn,im=compile_native(stack,"both",defect)
            q=Queue(pkt)
            if defect=="feedback":
                invalid,_=q.invoke(fn,True)
                require(baseline[:-32]==invalid[:-32] and baseline[-32:]!=invalid[-32:],"Propagation")
                replies["uncaptured_feedback"]=expect_refusal(wire.verify,pkt,invalid)
            else:
                invalid=reject("inject_"+defect,pkt,1,q=q,fn=fn)
            one=wire.pack([job],151,"unpoisoned")
            clean,_=Queue(one).invoke(fn,True)
            wire.verify(one,clean)
            inj[defect]=dict(**im,altered=digest(invalid),next_good=digest(clean))
        require(Queue(pkt).invoke(impl["both"],True)[0]==baseline,"Cache survived failed packet")
    sources={p.name:digest(p.read_bytes()) for p in (Path(__file__),HERE/"fixed_search.json")}
    print(json.dumps(dict(scope="x86-64 arithmetic only",positive=positive,negative=negative,
                          sources=sources,corrupted=replies,fault_builds=inj),sort_keys=True,indent=2))


if __name__=="__main__":
    main()
