"""Strict acceptance of an OP63 packet and its single proof frame.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: validate the signed clauses and certificates independently of the numerical search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: public proof of SAT or a specific contradiction
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes with separate clean solver tails
TAPE-NATIVE LOOP: verify the initial commitment, both closure flags, packet binding and public result
REPRO: repository Python -B -W error v16/check_scale_guest.py
HARDWARE DEPENDENCY: none for decoding
"""

import hashlib
import json
import struct

import repair
from repair import require,solver,STATUS,np
import native_op57 as op

HEADER=struct.Struct("<8s4I32s2I4s3I")
FIELDS=("opcode","mb_magic_ok","sha_abc","initrd_sha256","holo_json_sha256","sha_tape_before",
        "sha_tape_after","tape_restored_exact","diagnostic_restored_exact","diagnostic_effect",
        "extra_effect","status","shape","values","witness","seal")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def problem(pkt):
    require(len(pkt)>=HEADER.size,"Short packet")
    magic,v,code,flags,length,tag,seed,zero,leaf,n,m,again=HEADER.unpack_from(pkt)
    require((magic,v,code,flags,length,zero,leaf,again)==(b"HOLO140\0",1,63,1,16+6*m,0,b"S631",seed)
            and len(pkt)==80+6*m and 3<=n<=32767 and m<=33282,"Header")
    rows=np.frombuffer(pkt,dtype="<i2",offset=80).reshape(m,3)
    idx=np.sort(np.abs(rows.astype(np.int32)),axis=1)
    require(np.all(idx>0) and np.all(idx<=n) and np.all(idx[:,1:]>idx[:,:-1]),"Literals")
    deg=np.bincount(idx.ravel(),minlength=n+1)
    bound=int(np.sum(3*deg*(deg-1)))
    require(deg.max()<=255 and bound<=1500000,"Capacity")
    return n,m,rows,seed,tag.hex(),bound


def fixed_hex(value,size):
    require(type(value) is str and len(value)==size*2,"Hex length")
    data=bytes.fromhex(value)
    require(data.hex()==value,"Noncanonical bytes")
    return data


def commit(d):
    words=[d["status"],*d["shape"],*d["values"]]
    require(len(d["shape"])==3 and len(d["values"])==24 and
            all(type(k) is int and 0<=k<2**32 for k in words),"Result shape")
    return digest(b"".join(fixed_hex(d[key],32) for key in ("initrd_sha256","diagnostic_effect","extra_effect"))+
                  struct.pack("<28I",*words)+bytes.fromhex(d["witness"]))


def verify(pkt,wire):
    n,m,rows,seed,tag,capacity=problem(pkt)
    require(0<len(wire)<=16384 and wire.count(b"\n")==3,"Framing")
    d=json.loads(wire.split(b"\n")[1])
    require(type(d) is dict and tuple(d)==FIELDS and op.seal.frame(d)==wire,"Noncanonical reply")
    expected=digest(op.tapes(seed)[0])
    require(type(d["opcode"]) is int and d["opcode"]==63 and d["mb_magic_ok"] is True and
            d["sha_abc"]==digest(b"abc") and d["initrd_sha256"]==digest(pkt) and d["holo_json_sha256"]==tag
            and d["sha_tape_before"]==d["sha_tape_after"]==expected and d["tape_restored_exact"] is True
            and d["diagnostic_restored_exact"] is True,"Packet or tape binding")
    require(type(d["shape"]) is list and type(d["values"]) is list,"Record types")
    packed=fixed_hex(d["witness"],(n+7)//8)
    require(d["seal"]==commit(d),"Transcript")
    used,active,bound=d["shape"]
    require(active<=used<=bound==capacity and active<=n*(n-1)//2 and used%6==0
            and (used==0)==(active==0),"Support shape")
    status=d["status"]
    vals=d["values"]
    u=solver.recount(n,rows,packed)
    require(all(x<=m for x in vals[:6]) and vals[2]==min(vals[:2]) and vals[6]==1 and
            vals[4]==min(vals[8:10])==vals[12] and vals[3]==vals[10+int(vals[9]<vals[8])]
            and vals[8]<=vals[10]<=m and ((vals[8]==0 and vals[9]==vals[11]==0xffffffff)
                or (vals[8]>0 and vals[9]<=vals[11]<=m)),"Solver summary")
    require(status<=2 and u==vals[13] and vals[14]<=4096 and vals[15]<=8 and
            (status==1)==(u==0) and (status==1 or (u==vals[12] and vals[15]==0)),"Proof outcome")
    if status==2:
        repair.check_cube(rows,vals[16:])
    else:
        require(not any(vals[16:]),"Unexpected contradiction")
    return dict(status=STATUS[status],score=u,witness=digest(packed),n=n,m=m,dimension=n*(n-1)//2)
