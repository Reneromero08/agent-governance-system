"""Independent moment oracle and exhaustive address walk.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: establish the two-error radius and construct failures of moment-only decoding
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded fault recovery on arbitrary initial words
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: encode moments, disturb the occupied tape, solve for errors and check full restoration
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/moment_trials.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import ctypes as c
import hashlib
import json
import math
import struct

import moment_build as m
from moment_build import require,digest,U32

N,START,END,P=4096,4000,4008,65537
LEFT,RIGHT=b"\x81"*32,b"\x23"*32
ALL=0xffffffff


def sha(raw):
    return hashlib.sha256(raw).digest()


def expected(raw):
    words=struct.unpack("<4096I",raw)
    moments=[sum(((v>>shift)&65535)*pow(N-i,j,P) for i,v in enumerate(words)
                 if i<START or i>=END)%P for shift in (0,16) for j in range(4)]
    return struct.pack("<16I",*moments,*words[START:END])+sha(raw[4*END:])


def apply(raw,changes):
    buf=bytearray(raw)
    for i,mask in changes.items():
        word,=struct.unpack_from("<I",raw,4*i)
        struct.pack_into("<I",buf,4*i,word^mask)
    return bytes(buf)


class Trial:
    def __init__(self,codec,raw):
        self.codec,self.raw=codec,raw
        self.base=LEFT+raw+RIGHT
        self.buf=(U32*(N+16)).from_buffer_copy(self.base)
        self.t=c.byref(self.buf,32)
        self.back=(U32*40).from_buffer_copy(LEFT+bytes(96)+RIGHT)
        self.b=c.byref(self.back,32)
        self.plan=(U32*27).from_buffer_copy(LEFT+bytes(44)+RIGHT)
        self.p=c.byref(self.plan,32)
        self.original=expected(raw)
        self.work=sha(raw[:4*START])
        self.log=hashlib.sha256()
        self.count=0
        require(codec.encode(self.t,self.b)==96 and bytes(self.buf)==self.base and
                bytes(self.back)==LEFT+self.original+RIGHT,"Encoding")

    def check(self,changes,ok=True,candidate=None,wrong=False):
        # The entry bus is arbitrary and all its words can be destroyed.
        bus={i:ALL for i in range(START,END)}
        observed=apply(self.raw,{**changes,**bus})
        c.memmove(self.t,observed,len(observed))
        predictable=self.codec.plan(self.t,self.b,self.p)
        state=bytes(self.plan)
        require(state[:32]==LEFT and state[-32:]==RIGHT and bytes(self.buf)==LEFT+observed+RIGHT,
                "Plan bounds")
        n,*items=struct.unpack("<11I",state[32:-32])
        require(n<=2 and predictable in (0,1),"Plan length")
        rows=[]
        if predictable:
            for k in range(n):
                idx,lo,hi,old,new=items[5*k:5*k+5]
                require(idx<N and not START<=idx<END and
                        old==struct.unpack_from("<I",observed,4*idx)[0] and
                        [(a-b)%P for a,b in zip((new&65535,new>>16),(old&65535,old>>16))]==[lo,hi],
                        "Proposed values")
                rows.append([idx,new])
            require(len({r[0] for r in rows})==n,"Duplicate index")
        if ok or candidate is not None:
            indices=sorted(i for i in changes if i not in bus) if candidate is None else candidate
            require(predictable and sorted(rows)==[[i,struct.unpack_from("<I",self.raw,4*i)[0]]
                                                   for i in indices],"Prediction")
        work=bytes([self.work[0]^1])+self.work[1:] if wrong else self.work
        success=self.codec.repair(self.t,self.b,work)
        after=self.raw if ok else apply(self.raw,{i:v for i,v in changes.items() if i not in bus})
        require(success==int(ok) and bytes(self.buf)==LEFT+after+RIGHT and
                bytes(self.back)==LEFT+self.original+RIGHT,"Recovery "+str(list(changes)))
        self.log.update(sha(observed)+bytes((predictable,success))+sha(after)+work)
        self.count+=1
        return dict(proposed=rows if predictable else None,restored=bool(success),after=digest(after))

    def report(self):
        return dict(tape=digest(self.raw),record=self.original.hex(),cases=self.count,trace=self.log.hexdigest())


def run(stack):
    bound=math.comb(N+3,4)*65535
    require(bound<2**64 and P==2**16+1,"Bounds")
    a=m.Codec(stack)
    damaged=m.Codec(stack,True)
    noise=hashlib.shake_256(b"V16 two-error walk 01").digest(N*4)
    walk=Trial(a,noise)
    for i in range(N):
        j=(i+2053)%N
        walk.check({i:ALL})
        # A second permutation covers every position as the second fault too.
        lo=1<<(i%16)
        hi=1<<(16+(i//16)%16)
        walk.check({i:lo if i%2 else lo|hi,j:hi if i%2 else ALL})
    more=[]
    for raw in (bytes(N*4),b"\xff"*(N*4),struct.pack("<I",0x70008000)*N,noise):
        case=Trial(a,raw)
        for faults in ({},{0:ALL,4095:ALL},{3999:1,4008:65536},{4094:65536,4095:65536},
                       {88:65535,89:ALL},{0:1,3999:1},{4008:ALL,4095:ALL}):
            case.check(faults)
        more.append(case.report())
    raw=struct.pack("<I",0x70008000)*N
    special=Trial(a,raw)
    # Equal and opposite errors have zero mass, but two distinct locations.
    special.check({0:1,4095:0xffff})
    special.check({3999:1<<16,4008:0x1fff0000})
    bad={}
    for name,k in (("work",20),("reserved",4010)):
        null={k+j:0x8000^(0x8000+v) for j,v in enumerate((1,-4,6,-4,1))}
        alias=apply(raw,null)
        require(expected(raw)[:32]==expected(alias)[:32] and sha(raw)!=sha(alias),"Null control")
        bad[name]=special.check(null,False,[])
        bad[name+"_plus_one"]=special.check({**null,100:17},False,[100])
    bad["triple"]=special.check({0:1,3999:1,4095:1},False)
    bad["full"]=special.check(dict.fromkeys(range(N),ALL),False)
    bad["wrong_work"]=special.check({12:ALL},False,[12],True)
    omitted=Trial(damaged,noise)
    bad["suppressed"]=omitted.check({21:1,4094:ALL},False,[21,4094])
    bits=(sum(math.comb(N-8,i)*ALL**i for i in range(3))-1).bit_length()+256
    return dict(compiler=a.info,omission=damaged.info,max_sum=bound,information_bits=bits,
                walk=walk.report(),edges=more,controls=bad,other=special.report(),missing=omitted.report(),
                inverses=P-1,successes=walk.count+sum(t["cases"] for t in more)+2)


if __name__=="__main__":
    with ExitStack() as stack:
        print(json.dumps(run(stack),sort_keys=True,separators=(",",":")))
