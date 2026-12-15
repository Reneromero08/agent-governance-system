"""Lossless fixed-model packing and independent per-row OP57 verification.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: validate all 16,384 jobs before accepting any ordered result
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 words on each of two tapes and a shared immutable model
TAPE-NATIVE LOOP: bind each recovered result, all auxiliary checks and closure to the same packet
REPRO: repository Python -B -W error v16/fixed_search.py
HARDWARE DEPENDENCY: none for the decoder
"""

import hashlib
import struct
import seal
from native_op57 import packet
from reversible import require

HEAD=4908
STRIDE=1084
MAX_JOBS=16384
RESULT=seal.RESULT


def pack(jobs,seed,tag):
    require(1<=len(jobs)<=MAX_JOBS,"Job count")
    model=jobs[0][16:4880]
    commitment=hashlib.sha256(model[:2048]).digest()
    data=bytearray(struct.pack("<4sII",b"F611",len(jobs),seed)+model+commitment)
    for job in jobs:
        require(len(job)==5984 and job[:4]==b"N571" and job[16:4880]==model and
                job[5952:]==commitment,"Model or layout mismatch")
        data.extend(job[4:16])
        data.extend(job[4880:5952])
    return packet(61,bytes(data),seed,tag)


def parse(pkt):
    require(len(pkt)>=64+HEAD,"Short packet")
    magic,v,op,flags,nbytes,holo,seed,res=struct.unpack_from("<8sIIII32sII",pkt)
    kind,n,mirror=struct.unpack_from("<4sII",pkt,64)
    require(magic==b"HOLO140\0" and v==flags==1 and op==61 and not res and
            kind==b"F611" and mirror==seed and 1<=n<=MAX_JOBS and
            len(pkt)-64==nbytes==HEAD+STRIDE*n,"Packet domain")
    require(hashlib.sha256(pkt[76:2124]).digest()==pkt[4940:4972],"Model commitment")
    return n,seed,holo


def jobs(pkt):
    n,_,_=parse(pkt)
    weights=pkt[76:4940]
    stamp=pkt[4940:4972]
    for index in range(n):
        i=64+HEAD+STRIDE*index
        yield b"N571"+pkt[i:i+12]+weights+pkt[i+12:i+STRIDE]+stamp


def verify(pkt,wire,*,revision2=None):
    """Reconstruct every byte. No partial results escape on a late failure.

    If the revision 2 control is supplied, verify its entire common transcript
    and independent selection records against this same mathematical oracle.
    """
    n,seed,holo=parse(pkt)
    require(len(wire)==36+RESULT.size*n and wire[:4]==b"C611","Incomplete batch")
    if revision2 is not None:
        require(len(revision2)==len(wire) and revision2[:4]==b"C611","Revision 2 frame")
    _,full=seal.tape_digests(seed)
    env=dict(sha_abc=seal.ABC,initrd_bytes=len(pkt),initrd_sha256=hashlib.sha256(pkt).hexdigest(),
             holo_json_sha256=holo.hex(),tape_bytes=16384,sha_tape_before=full.hex(),sha_tape_after=full.hex())
    h=hashlib.sha256()
    old=hashlib.sha256()
    masks=[0]*16
    for i,job in enumerate(jobs(pkt)):
        off=4+RESULT.size*i
        row=RESULT.unpack_from(wire,off)
        msg=seal.leaf(job,env,row)
        masks[row[0]]+=1
        h.update(seal.frame(msg))
        if revision2 is not None:
            legacy=RESULT.unpack_from(revision2,off)
            require(legacy[:9]==(0,*row[1:9]) and legacy[-1].hex()==msg["factor_check"]["selected_sha256"],
                    "Changed historical result")
            msg.pop("guarded_feedback")
            old.update(seal.frame(msg))
    require(h.digest()==wire[-32:],"Ordered transcript differs")
    if revision2 is not None:
        require(old.digest()==revision2[-32:],"Revision 2 transcript differs")
    return dict(count=n,masks=masks,transcript=h.hexdigest())


def fixture(seed,n,*,sparse=False):
    """Deterministic distinct signed inputs with known invertible field systems."""
    require(1<=n<=MAX_JOBS,"Fixture count")
    key=b"F611/panel/"+struct.pack("<I?",seed,sparse)
    source=hashlib.shake_256(key).digest(4864)
    values=list(struct.unpack("<2432h",source))
    for i in range(1024):
        values[i]=(values[i]//41 if not sparse or i%23==0 else 0)
    for i in range(2048,2432):
        values[i]//=35
    model=struct.pack("<2432h",*values)
    commitment=hashlib.sha256(model[:2048]).digest()
    data=bytearray(struct.pack("<4sII",b"F611",n,seed)+model+commitment)
    for i in range(n):
        raw=hashlib.shake_256(key+b"/job/"+struct.pack("<I",i)).digest(1100)
        data.extend(struct.pack("<III",1+i%4,(i*197)%4097,i%9 if i%9<8 else 255))
        data.extend(raw[:880])
        draft=struct.unpack_from("<4I",raw,880)
        target=list(draft)
        if i%5<4:
            target[i%5]^=1
        data.extend(struct.pack("<8I",*draft,*target))
        a=list(struct.unpack_from("<64H",raw,912))
        for r in range(8):
            for col in range(r,8):
                a[8*r+col]=int(r==col)
        sol=struct.unpack_from("<8H",raw,1040)
        rhs=[sum(a[8*r+j]*sol[j] for j in range(8))%seal.PRIME for r in range(8)]
        data.extend(struct.pack("<80H",*a,*rhs,*sol))
    return packet(61,bytes(data),seed,f"p{seed}_{n}_{int(sparse)}")
