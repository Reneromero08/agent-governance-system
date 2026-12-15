"""Pairwise catalytic conjugation and an independent shear interpreter.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: one million consecutive reversible and numerically checked transitions
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: two distinct borrowed words per step in an occupied 4000-word work prefix
TAPE-NATIVE LOOP: unmix dirty state, translate, mix, extract, invert, verify, then advance
REPRO: python3 -B v16/reversible.py
HARDWARE DEPENDENCY: none for this host model
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import time

MASK = 0xffffffff
TRACE = struct.Struct("<III")
HERE = Path(__file__).resolve().parent


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def initial(seed, length):
    raw = hashlib.shake_256(b"V16/hermite/1"+seed.to_bytes(4,"little")).digest(64*length+12)
    state,x,y = struct.unpack_from("<3I", raw)
    words = [struct.unpack_from(f"<{length}I",raw,12+4*length*i) for i in range(16)]
    return (state or 1,x|1,y),words


def tape_words(seed):
    out = []
    for _ in range(4096):
        seed = (1664525*seed+1013904223)&MASK
        out.append(seed)
    return out


def successor(s):
    s ^= (s<<13)&MASK
    s ^= s>>17
    return s^((s<<5)&MASK)


def interpret(program, x, y):
    """Clean, unfused numerical oracle. Apply each instruction to the current pair."""
    for i, k in enumerate(program):
        if i%2:
            y = (y+k*x)&MASK
        else:
            x = (x+k*y)&MASK
    return x,y


def compile_map(program):
    """Compose from the last instruction backwards by updating columns."""
    a,b,c,d = 1,0,0,1
    for i in reversed(range(len(program))):
        k = program[i]
        if i&1:
            a,c = (a+b*k)&MASK,(c+d*k)&MASK
        else:
            b,d = (b+a*k)&MASK,(d+c*k)&MASK
    require((a*d-b*c)&MASK==1, "Noninvertible compilation")
    require((a,c)==interpret(program,1,0) and (b,d)==interpret(program,0,1),"Wrong composition")
    return a,b,c,d


def linear(t, i, j, a,b,c,d):
    x,y = t[i],t[j]
    t[i],t[j] = (a*x+b*y)&MASK,(c*x+d*y)&MASK


def stage(t, i, j, m, x, y, omit=None):
    """Recover the result only from the changed cells, then execute the inverse."""
    a,b,c,d = m
    if i==j or (a*d-b*c)&MASK != 1:
        raise ValueError("Invalid route or matrix")
    u,v = t[i],t[j]
    linear(t,i,j,d,-b,-c,a)
    if omit != "input":
        t[i],t[j] = (t[i]+x)&MASK,(t[j]+y)&MASK
    linear(t,i,j,a,b,c,d)
    result = (t[i]-u)&MASK,(t[j]-v)&MASK
    linear(t,i,j,d,-b,-c,a)
    if omit not in ("input","undo"):
        t[i],t[j] = (t[i]-x)&MASK,(t[j]-y)&MASK
    linear(t,i,j,a,b,c,d)
    if (t[i],t[j])!=(u,v) or result!=((a*x+b*y)&MASK,(c*x+d*y)&MASK):
        t[i],t[j] = u,v
        raise ValueError("Failed restoration or result")
    return result


def payload(seed, length, steps):
    (state,x,y),programs = initial(seed,length)
    return struct.pack("<4s5I", b"R601",steps,length,state,x,y)+b"".join(
        struct.pack(f"<{length}I",*p) for p in programs)


def experiment(seed, length, steps):
    require(1 <= length <= 128 and 1 <= steps <= 1_000_000,"Outside experiment range")
    start = time.perf_counter_ns()
    (s,x,y),programs = initial(seed,length)
    tape = tape_words(seed)
    initial_pair = x,y
    before = tuple(tape)
    hits = [0]*4000
    selected = [0]*16
    maps = [compile_map(p) for p in programs]
    transcript = hashlib.sha256()
    checkpoints = []
    rx,ry = x,y
    setup = time.perf_counter_ns()
    for k in range(1,steps+1):
        s = successor(s)
        index = s>>28
        i = s%4000
        j = (i+1+((s>>16)%3999))%4000
        x,y = stage(tape,i,j,maps[index],x,y)
        rx,ry = interpret(programs[index],rx,ry)
        if (x,y)!=(rx,ry) or tape[i]!=before[i] or tape[j]!=before[j]:
            raise AssertionError(f"Disagreement at {k}")
        hits[i]+=1
        hits[j]+=1
        selected[index]+=1
        transcript.update(TRACE.pack(s,x,y))
        if k%50000==0 or k==steps:
            checkpoints.append([k,s,x,y])
    done = time.perf_counter_ns()
    require(tuple(tape)==before,"Final tape mismatch")
    # Independently reverse the output chain. The selection stream is a
    # bijective xorshift, so it too can be reversed with no per-step log.
    last = s,x,y
    for _ in range(steps):
        a,b,c,d = maps[s>>28]
        x,y = (d*x-b*y)&MASK,(a*y-c*x)&MASK
        for shift in (5,10,20):
            s ^= (s<<shift)&MASK
        s ^= s>>17
        for shift in (13,26):
            s ^= (s<<shift)&MASK
    require((s,x,y)==initial(seed,length)[0],"Reverse did not recover exact initial state")
    reversed_at = time.perf_counter_ns()
    tape_hash = lambda t:hashlib.sha256(struct.pack("<4096I",*t)).hexdigest()
    return dict(seed=seed,length=length,steps=steps,initial=[s,*initial_pair],last=last,
                workload_sha256=hashlib.sha256(payload(seed,length,steps)).hexdigest(),
                stage_trace_sha256=transcript.hexdigest(), checkpoints=checkpoints,
                before=tape_hash(before),after=tape_hash(tape), reverse=[s,x,y],
                dirty_words_visited=sum(n>0 for n in hits), min_visits=min(hits),max_visits=max(hits),
                program_uses=selected,setup_ns=setup-start,
                checked_forward_ns=done-setup,reverse_ns=reversed_at-done)


def controls():
    count = 0
    for seed in (0,1,17,0xffffffff):
        tape = tape_words(seed)
        orig = tape.copy()
        for length in (1,2,3,16,31,32,127,128):
            _,programs = initial(seed,length)
            for p in programs:
                m = compile_map(p)
                for x,y in ((1,0),(0,1),(0xffffffff,0x80000000)):
                    for mode in ("input","undo"):
                        try:
                            stage(tape,0,3999,m,x,y,mode)
                        except ValueError as error:
                            require(str(error)=="Failed restoration or result" and tape==orig,"Rollback")
                            count+=1
                        else:
                            raise AssertionError("Omission survived")
                    require(stage(tape,0,3999,m,x,y)==interpret(p,x,y) and tape==orig,"Reference edge")
    for i,j,m in ((0,0,(1,0,0,1)), (2,3,(0,0,0,0))):
        try:
            stage(tape,i,j,m,1,1)
        except ValueError as error:
            require(str(error)=="Invalid route or matrix" and tape==orig,"Bad admission")
        else:
            raise AssertionError("Unsafe operation")
    return dict(omissions=count, edge_inputs=count//2, admission_rejections=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=1_000_000)
    args = parser.parse_args()
    record = dict(scope="Python host model, full clean interpreter and reverse replay. No VM timing.",
                  checks=controls(), result=experiment(0x601CA71,32,args.steps),
                  sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           [Path(__file__),HERE/"reversible.h"]})
    print(json.dumps(record,indent=2,sort_keys=True))
