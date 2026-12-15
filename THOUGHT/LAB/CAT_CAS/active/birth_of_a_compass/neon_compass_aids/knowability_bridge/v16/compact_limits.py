"""Exercise exact S631 resource limits and repeated signed clauses.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve the complete OP63 witness with no new static scratch bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/compact_limits.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import struct

import compact_probe as probe
import compact_checked as checked
from compact_checked import b,d,p,digest,HERE,require
from power_pairs import np
import scale_verify as proof

SEED=0x43f00000
DEGREES=(255,)*7+(216,13,4,2)


def stars(degrees):
    # Give each center disjoint leaves, so the degree upper bound is tight.
    base=len(degrees)+1
    rows=[]
    for i,dg in enumerate(degrees):
        for k in range(dg):
            rows.append((i+1,-base,base+1))
            base+=2
    return base-1,np.asarray(rows,dtype="<i2")


def random_case(i):
    rng=np.random.default_rng(SEED+i)
    n=int(rng.integers(5,68))
    size=int(rng.integers(1,2*n+1))
    group=p.fixture(n,size,SEED+400+i,"random")
    rows=group[rng.integers(0,size,size=1+(i*41)%211)].copy()
    rows*=rng.choice([-1,1],size=rows.shape).astype("<i2")
    rng.permuted(rows,axis=1,out=rows)
    return n,rows


def evaluate():
    with ExitStack() as stack:
        old,image=b.native(stack)
        new=checked.Native(stack)
        require(image==d.PRIOR["images"]["main"] and new.image==json.loads(
                (HERE/"check_compact.json").read_bytes())["alternating"]["images"]["main"],"Build changed")
        stream,_=p.build(stack,"stream")
        audit=probe.Probe(stack,d.DEFAULT)
        n,edge=stars(DEGREES)
        active=probe.formula(audit,stream,"capacity",n,edge)
        require(active["meta"][:3]==[1500000,1000000+len(edge),1500000],"Exact limit")
        active.pop("elapsed_ns")
        summary=Counter()
        answers=[]
        sha=hashlib.sha256()
        for i in range(257):
            variables,rows=(n,edge) if i==256 else random_case(i)
            packet=b.packet(variables,rows,SEED+i)
            raw,_,allowed=b.invoke(new.entry,packet)
            reference,_,reference_ok=b.invoke(old,packet)
            new.guard.verify()
            require(raw==reference and allowed==reference_ok==1,"Unequal callback "+str(i))
            cert=proof.verify(packet,raw)
            summary[cert["status"]]+=1
            answers.append([digest(packet),digest(raw)])
            sha.update(struct.pack("<II",len(packet),len(raw))+packet+raw)
        bad={}
        for key,degrees in (("terms",(*DEGREES,2)),("degree",(256,))):
            n,rows=stars(degrees)
            pkt=b.packet(n,rows,SEED+350)
            try:
                proof.problem(pkt)
            except ValueError as exc:
                require(str(exc)=="Capacity","Wrong failure")
            else:
                raise ValueError("Host accepted "+key)
            wire,_,allowed=b.invoke(new.entry,pkt,False)
            require(not allowed and json.loads(wire.splitlines()[1])["error"]=="invalid_body","Admission "+key)
            new.guard.verify()
            bad[key]=dict(packet=digest(pkt),frame=digest(wire),bound=sum(3*z*(z-1) for z in degrees))
        files=(Path(__file__),HERE/"check_compact.json",HERE/"compact_frontier.json",HERE/"scale_verify.py")
        return dict(scope="Native host. 256 repeated-clause inputs and a tight degree-sum boundary.",
                    summary=dict(summary),ordered_io=sha.hexdigest(),exact=active,limits=bad,
                    cases=answers,sources={f.name:digest(f.read_bytes()) for f in files})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--derive",action="store_true")
    args=parser.parse_args()
    result=evaluate()
    if args.derive:
        print(json.dumps(result,sort_keys=True,separators=(",",":")))
    else:
        require(result==json.loads((HERE/"compact_limits.json").read_bytes()),"Boundary drift")
        print("PASS 257 exact frames, two boundary refusals and full capacity trace")
