"""A closing two-step trace can hide failed intermediate restoration.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: falsify a read-after-undo stage without independent closure evidence
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: this is a finite R601 recovery control
CARRIER: catalytic_tape
GEOMETRY: two successive routes reuse work word 3450 with distinct second words
TAPE-NATIVE LOOP: suppress input, observe, invert, extract, check each boundary and final closure
REPRO: python3 -B v16/shadow_control.py
HARDWARE DEPENDENCY: none
"""

import hashlib
import json
from pathlib import Path
import struct
from reversible import HERE, MASK, TRACE, compile_map, linear, require, successor, tape_words
from verify_chain import read, reference, sha


def fixture():
    for seed in range(1,200_000):
        s1 = successor(seed)
        s2 = successor(s1)
        if s1%4000==s2%4000 and s1>>28!=s2>>28:
            break
    else:
        raise AssertionError("Expected a route collision")
    # On (1,0) the first map is identity and the second maps to (-1,0).
    programs = [[0]*4 for _ in range(16)]
    programs[s2>>28]=[0,-2,1,-2]
    return struct.pack("<4s5I",b"R601",2,4,seed,1,0)+b"".join(
        struct.pack("<4i",*p) for p in programs)


def replay(blob,seed,suppress):
    n,s,x,y,programs = read(blob)
    tape = tape_words(seed)
    initial = tape.copy()  # External observer only, inaccessible to the candidate.
    observations = []
    trace = hashlib.sha256()
    for _ in range(n):
        s=successor(s)
        i=s%4000
        j=(i+1+(s>>16)%3999)%4000
        a,b,c,d=compile_map(programs[s>>28])
        linear(tape,i,j,d,-b,-c,a)
        if not suppress:
            tape[i],tape[j]=(tape[i]+x)&MASK,(tape[j]+y)&MASK
        linear(tape,i,j,a,b,c,d)
        u,v=tape[i],tape[j]
        linear(tape,i,j,d,-b,-c,a)
        tape[i],tape[j]=(tape[i]-x)&MASK,(tape[j]-y)&MASK
        linear(tape,i,j,a,b,c,d)
        got=(u-tape[i])&MASK,(v-tape[j])&MASK
        require(got==((a*x+b*y)&MASK,(c*x+d*y)&MASK),"Control failed to mask a fault")
        x,y=got
        trace.update(TRACE.pack(s,x,y))
        observations.append(dict(i=i,j=j,program=s>>28,output=got,cell=tape[i],closed=tape==initial))
    require(tape==initial and trace.hexdigest()==reference(blob)["trace_sha256"],"End mismatch")
    require([o["closed"] for o in observations]==[not suppress,True],"Unexpected step visibility")
    return dict(start=initial[observations[0]["i"]],trace=trace.hexdigest(),steps=observations,
                tape_sha256=sha(struct.pack("<4096I",*tape)))


if __name__ == "__main__":
    blob = fixture()
    seeds = [0,1,17,0xffffffff,0x601ca71]
    for seed in seeds:
        replay(blob,seed,False)
        replay(blob,seed,True)
    print(json.dumps(dict(payload_sha256=sha(blob),seeds=seeds,normal=replay(blob,17,False),
                suppressed=replay(blob,17,True),sources={p.name:sha(p.read_bytes()) for p in
                (Path(__file__),HERE/"reversible.py",HERE/"verify_chain.py")}),sort_keys=True,indent=2))
