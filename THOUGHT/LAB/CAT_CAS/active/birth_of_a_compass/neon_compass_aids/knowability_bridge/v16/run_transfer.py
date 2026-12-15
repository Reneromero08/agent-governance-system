"""Run a selected transfer with the existing signed-triple receipt format.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: offer measured transfers with the same witness and binding policy as the previous CLI
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/run_transfer.py --demo cube --op 4 --layout packed
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import argparse
from contextlib import ExitStack
import json
import struct
import sys

import run_cavity as reference
from run_cavity import prior,reader,check,envelope,cube,job_for,oracle,cg,z,require,digest,HERE,read
import check_transfer as tests
from transfer_stage import tune

PIN="25213424eb3cd1904ff73954b3979ea2c4cfa1007d740eb5623722f2842a8ab5"
LAYOUTS=tests.LAYOUTS


def pins():
    record=json.loads(z.build.pin(HERE/"check_transfer.json",PIN))
    for name,sha in record["sources"].items():
        z.build.pin(HERE/name,sha)
    require(record["plans"]=={k:list(v) for k,v in tests.candidates().items()},"Changed solver")
    reference.pins()
    return record


def solve(job,layout):
    record=pins()
    with ExitStack() as stack:
        runner=tune.Candidate(stack,*record["plans"][layout])
        require(runner.info==record["images"][layout],"Changed build")
        (wire,_,diag),_=runner.invoke(job)
        if job.code==4:
            require(diag==oracle.solve(job.problem,job.diag,8,0,4,False,True)[1],"Skip image")
    return envelope(job,json.loads(wire.splitlines()[1]))


def main():
    p=argparse.ArgumentParser(description="Signed triples with measured tape updates")
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo",choices=("cube","cutoff","fan"))
    source.add_argument("--dimacs",help="Signed triples from FILE or -")
    p.add_argument("--op",type=int,choices=cg.CODES,default=22)
    p.add_argument("--layout",choices=LAYOUTS,default="prefix")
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
