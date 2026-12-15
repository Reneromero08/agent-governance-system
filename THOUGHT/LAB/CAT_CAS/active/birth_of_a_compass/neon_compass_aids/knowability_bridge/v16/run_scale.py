"""Run the native OP63 experiment on signed triples, or check a retained proof.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: make finite SAT, UNSAT and UNKNOWN outcomes independently replayable
BRANCH_STATUS: OPEN
OFF_MOONSHOT: public formula and witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word arrays and charged high-variable tails
TAPE-NATIVE LOOP: require both tape closures and a verified assignment or eight-clause proof
REPRO: repository Python -B -W error v16/run_scale.py --demo sat
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 to solve, no compiler for verification
"""

import argparse
from contextlib import ExitStack
import itertools
import json
from pathlib import Path
import re
import sys

import scale_build as b
from scale_build import p,op,solver,digest,HERE,require
import scale_verify as proof

MAX_FORMULA=2*1024*1024
MAX_REPLY=32768
SEED=151
TEST_SHA="a8bf30f9c7f1432a582f5db1e0ca8842f0d637229489e1579906eb43b0e25dbe"
DEMOS=("sat","cube","unknown","large")


def dimacs(data):
    require(len(data)<=MAX_FORMULA,"DIMACS file exceeds 2 MiB")
    header=None
    rows=[]
    clause=[]
    for line in data.decode("ascii").splitlines():
        fields=line.split()
        if not fields or fields[0]=="c":
            continue
        if header is None:
            require(len(fields)==4 and fields[:2]==["p","cnf"] and all(
                    re.fullmatch(r"[0-9]{1,5}",f) for f in fields[2:]),"Expected a p cnf header")
            n,m=header=tuple(map(int,fields[2:]))
            require(3<=n<=32767 and 0<=m<=33282,"Outside S631 dimensions")
            continue
        for token in fields:
            if token=="0":
                require(len(clause)==3 and len(rows)<m,"Expected a signed triple")
                rows.append(clause)
                clause=[]
            else:
                require(len(clause)<3 and re.fullmatch(r"-?[1-9][0-9]{0,4}",token),"Invalid literal")
                lit=int(token)
                require(abs(lit)<=n and abs(lit) not in map(abs,clause),"Bad variable number or repeated variable")
                clause.append(lit)
    require(header and not clause and len(rows)==m,"Clause count or missing terminator")
    return n,p.np.asarray(rows,dtype="<i2").reshape(m,3)


def example(label):
    require(label in DEMOS,"Unknown demo")
    if label in ("sat","cube"):
        lines=[(a,b_*2,c*3) for a,b_,c in itertools.product((-1,1),repeat=3)]
        return 3,p.np.asarray(lines[:7 if label=="sat" else 8],dtype="<i2"),SEED
    r=b.RESULT["held"][0 if label=="unknown" else -1]["ref"]
    return r["n"],solver.problem(r["n"],r["m"],r["seed"],r["kind"]),r["seed"]


def read_file(name,limit):
    if name=="-":
        data=sys.stdin.buffer.read(limit+1)
    else:
        path=Path(name)
        require(path.is_file(),"Expected an ordinary file")
        with path.open("rb") as f:
            data=f.read(limit+1)
    require(len(data)<=limit,"Input too large")
    return data


def envelope(pkt,raw):
    result=proof.verify(pkt,raw)
    result["assignment_sha256"]=result.pop("witness")
    result["violations"]=result.pop("score")
    body=dict(format="S631-native-v1",result=result,receipt=json.loads(raw.splitlines()[1]))
    return json.dumps(body,separators=(",",":"),allow_nan=False).encode("ascii")+b"\n"


def check(pkt,data):
    require(0<len(data)<=MAX_REPLY,"Answer size")
    obj=json.loads(data)
    require(type(obj) is dict and type(obj.get("receipt")) is dict,"Missing receipt")
    wire=op.seal.frame(obj["receipt"])
    require(envelope(pkt,wire)==data,"Noncanonical or altered answer")
    return obj["result"]


def solve(pkt):
    proof.problem(pkt)
    test=json.loads(b.pin(HERE/"check_scale_guest.json",TEST_SHA))
    for name,sha in test["sources"].items():
        b.pin(HERE/name,sha)
    with ExitStack() as stack:
        entry,image=b.native(stack)
        require(image==test["images"]["main"],"Re-run the compiler preflight for this toolchain")
        raw,_,_=b.invoke(entry,pkt)
    return envelope(pkt,raw)


def main():
    parser=argparse.ArgumentParser(description="Native OP63 calculation or public certificate replay.")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo",choices=DEMOS)
    group.add_argument("--dimacs",metavar="FILE",help="Signed triples in DIMACS CNF. Use - for standard input.")
    parser.add_argument("--verify",metavar="ANSWER",help="Check previous output without searching. Use - for stdin.")
    opt=parser.parse_args()
    try:
        require(not (opt.dimacs=="-" and opt.verify=="-"),"Only one input can use stdin")
        if opt.demo:
            n,rows,seed=example(opt.demo)
        else:
            n,rows=dimacs(read_file(opt.dimacs,MAX_FORMULA))
            seed=SEED
        pkt=b.packet(n,rows,seed)
        proof.problem(pkt)
        if opt.verify:
            record=check(pkt,read_file(opt.verify,MAX_REPLY))
            print(json.dumps(dict(checked=True,**record),separators=(",",":")))
        else:
            sys.stdout.buffer.write(solve(pkt))
    except (OSError,ValueError,KeyError,TypeError,RecursionError,OverflowError) as error:
        parser.error(str(error))


if __name__=="__main__":
    main()
