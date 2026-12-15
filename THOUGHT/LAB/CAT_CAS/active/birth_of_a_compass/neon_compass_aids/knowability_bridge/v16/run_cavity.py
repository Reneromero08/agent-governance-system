"""Run the checked occupied-tape solver or verify an answer from DIMACS.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: check all seven signed-triple solvers and independently replay standalone OP4
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/run_cavity.py --op 4 --demo cube
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import struct
import sys

import run_multiplicity as prior
from run_multiplicity import reader
import cavity_time as panel
from cavity_time import cg,z,g,require,op,digest,HERE,read,oracle,DENSE,Direct

PIN="950f0bd20c3a60a7afca064d45d2b418b4cf88410b154d87edd0c22adb341d63"
LAYOUTS={"dense":DENSE,"bitmap":g.FAST,"prefix":g.SMALL}


def pins():
    record=json.loads(z.build.pin(HERE/"check_cavity.json",PIN))
    for doc in (record,read("cavity_time"),read("check_cavity_steps")):
        for k,v in doc["sources"].items():
            z.build.pin(HERE/k,v)
    require(panel.chosen()==record["mode"]=="signed","Unreviewed selection")
    prior.pins()
    return record


def job_for(data,code):
    if code!=4:
        return prior.dimacs(data,code)
    n,rows=reader.dimacs(data)
    require(n<=600 and len(rows)<=4096,"OP4 dimensions")
    payload=hashlib.shake_256(b"cv4"+rows.tobytes()).digest(2*n)
    soft=list(struct.unpack("<%dh"%n,payload))
    problem=(soft,rows.tolist())
    packet=op.packet(4,oracle.pack(problem,16,16),151,"cv_dimacs")
    job=Direct(packet)
    job.problem=problem
    return job


def cube(code):
    data=b"p cnf 3 8\n"+b"".join(b"%d %d %d 0\n"%row for row in oracle.CUBE)
    return job_for(data,code)


def envelope(job,msg):
    require(type(msg) is dict and "error" not in msg and type(msg.get("final_unsat")) is int,"Missing result")
    if job.code!=4:
        return prior.envelope(job,msg)
    # OP4 has a separately derived exact model, so include both diagnostic
    # outcomes and the intermediate in addition to the witness check.
    wire=op.seal.frame(msg)
    panel.verify4(job,job.problem,wire)
    clean,tape=oracle.solve(job.problem,job.primary,16,16,4)
    altered,diag=oracle.solve(job.problem,job.diag,16,16,4,True)
    _,skipped=oracle.solve(job.problem,diag,8,0,4,False,True)
    expected=dict(opcode=4,op_name="WALL4_BETHE_RBP_CAVITY",mb_magic_ok=True,sha_abc=op.seal.ABC,
                  initrd_bytes=len(job.pkt),initrd_sha256=digest(job.pkt),holo_json_sha256=job.pkt[24:56].hex(),
                  tape_bytes=16384,sha_tape_before=digest(job.primary),sha_tape_after=digest(tape),
                  tape_restored_exact=tape==job.primary,n_vars=len(job.problem[0]),m_clauses=len(job.problem[1]),
                  initial_unsat=clean[0],after_bethe_unsat=clean[1],final_unsat=clean[2],
                  witness="".join("1" if v==1 else "0" for v in clean[3:]),corrupt_tape_unsat=altered[2],
                  nk_corrupt_detected=altered[2]>0,nk_skip_uncompute_detected=skipped!=diag)
    require(wire==op.seal.frame(expected) and diag==job.diag,"OP4 arithmetic or binding mismatch")
    result=dict(status="SAT" if clean[2]==0 else "UNKNOWN",violations=clean[2],
                witness=expected["witness"],packet_sha256=digest(job.pkt))
    return json.dumps(dict(format="cavity-direct-v1",result=result,receipt=expected),
                      allow_nan=False,separators=(",",":")).encode("ascii")+b"\n"


def check(job,raw):
    require(0<len(raw)<=reader.MAX_REPLY,"Answer size")
    doc=json.loads(raw)
    require(type(doc) is dict and raw==envelope(job,doc["receipt"]),"Answer changed")
    return doc["result"]


def solve(job,layout):
    record=pins()
    plan=LAYOUTS[layout]
    with ExitStack() as stack:
        runner=cg.Candidate(stack,plan,record["mode"])
        require(runner.info==record["images"][plan],"Build changed")
        (wire,_,diag),_=runner.invoke(job)
        if job.code==4:
            require(diag==oracle.solve(job.problem,job.diag,8,0,4,False,True)[1],"Skip image")
    return envelope(job,json.loads(wire.splitlines()[1]))


def main():
    p=argparse.ArgumentParser(description="Checked native Wall 4 solver")
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo",choices=("cube","cutoff","fan"))
    source.add_argument("--dimacs",help="Signed triples from FILE or -")
    p.add_argument("--op",type=int,choices=cg.CODES,default=22)
    p.add_argument("--layout",choices=LAYOUTS,default="dense")
    p.add_argument("--verify",metavar="ANSWER",help="Verify a saved answer without calling C")
    args=p.parse_args()
    try:
        require(__debug__ and not (args.dimacs==args.verify=="-"),"Interpreter or input streams")
        if args.demo=="cube":
            job=cube(args.op)
        elif args.demo=="cutoff":
            require(args.op in z.CODES,"Cutoff demo needs a restart solver")
            job=prior.runner.demo(args.op)
        elif args.demo=="fan":
            job=prior.fan(args.op)
        else:
            job=job_for(reader.read_file(args.dimacs,reader.MAX_FORMULA),args.op)
        if args.verify:
            print(json.dumps(check(job,reader.read_file(args.verify,reader.MAX_REPLY)),sort_keys=True))
        else:
            sys.stdout.buffer.write(solve(job,args.layout))
    except (ValueError,OSError,TypeError,KeyError,OverflowError,RecursionError,struct.error) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
