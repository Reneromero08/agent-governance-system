"""Strict independent S641 formula and certificate verification.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: execute the complete OP11 numerical calculation at over 520000 active variables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/check_wide.py
HARDWARE DEPENDENCY: none for verification
"""

import json
import struct

import scale_verify as prior
from scale_verify import require,digest,fixed_hex,STATUS,np,op,repair


def problem(pkt):
    require(len(pkt)>=80,"Short S641 header")
    magic,v,code,flags,size,tag,seed,zero,leaf,n,m,again=prior.HEADER.unpack_from(pkt)
    require((magic,v,code,flags,size,zero,leaf,again)==(b"HOLO140\0",1,64,1,16+12*m,0,b"S641",seed)
            and len(pkt)==80+12*m and 3<=n<=524287 and m<=524287,"Header")
    shape=dict(schema_version="1.4.0",tag="S641",opcode=64,payload_bytes=size)
    require(digest(json.dumps(shape,sort_keys=True).encode())==tag.hex(),"Description hash")
    rows=np.frombuffer(pkt,dtype="<i4",offset=80).reshape(m,3)
    idx=np.sort(np.abs(rows.astype(np.int64)),axis=1)
    require(np.all(idx>0) and np.all(idx<=n) and np.all(idx[:,1:]>idx[:,:-1]),"Literals")
    deg=np.bincount(idx.ravel(),minlength=n+1)
    limit=int(np.sum(3*deg*(deg-1)))
    require(deg.max()<=16 and limit<=9437184,"Fanout")
    return n,m,rows,seed,tag.hex(),limit


def recount(n,rows,packed):
    require(len(packed)==(n+7)//8 and (n%8==0 or packed[-1]>>(n%8)==0),"Padding")
    def hit(z):
        i=abs(z)-1
        return ((packed[i//8]>>(i%8))&1)==(z>0)
    return sum(not (hit(a) or hit(b) or hit(c)) for a,b,c in struct.iter_unpack("<3i",rows))


def verify(pkt,wire):
    n,m,rows,seed,tag,limit=problem(pkt)
    require(0<len(wire)<=140000 and wire.count(b"\n")==3,"Framing")
    d=json.loads(wire.split(b"\n")[1])
    require(type(d) is dict and tuple(d)==prior.FIELDS and op.seal.frame(d)==wire,"Noncanonical reply")
    before=digest(op.tapes(seed)[0])
    require(type(d["opcode"]) is int and d["opcode"]==64 and d["mb_magic_ok"] is True and
            d["sha_abc"]==digest(b"abc") and d["initrd_sha256"]==digest(pkt) and
            d["holo_json_sha256"]==tag and d["sha_tape_before"]==d["sha_tape_after"]==before and
            d["tape_restored_exact"] is True and d["diagnostic_restored_exact"] is True,"Bindings")
    require(type(d["shape"]) is list and type(d["values"]) is list,"Record types")
    packed=fixed_hex(d["witness"],(n+7)//8)
    require(d["seal"]==prior.commit(d),"Transcript")
    used,cells,bound=d["shape"]
    require(cells<=used<=bound==limit and cells<=min(n*(n-1)//2,2*used//3+3*m)
            and used%6==0 and (used==0)==(cells==0),"Support")
    code=d["status"]
    r=d["values"]
    require(all(x<=m for x in r[:6]) and r[2]==min(r[:2]) and r[6]==1 and
            r[4]==min(r[8:10])==r[12] and r[3]==r[10+int(r[9]<r[8])] and
            r[8]<=r[10]<=m and ((r[8]==0 and r[9]==r[11]==0xffffffff)
                or (r[8]>0 and r[9]<=r[11]<=m)),"Search summary")
    bad=recount(n,rows,packed)
    require(code<=2 and bad==r[13] and r[14]<=4096 and r[15]<=8 and
            (code==1)==(bad==0) and (code==1 or (bad==r[12] and r[15]==0)),"Certificate")
    if code==2:
        repair.check_cube(rows,r[16:])
    else:
        require(not any(r[16:]),"Unexpected contradiction")
    return dict(status=STATUS[code],violations=bad,witness=digest(packed),n=n,m=m,dimension=n*(n-1)//2)
