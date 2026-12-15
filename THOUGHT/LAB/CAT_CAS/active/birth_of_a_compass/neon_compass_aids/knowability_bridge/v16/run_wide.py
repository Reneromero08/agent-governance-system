"""Solve a wide signed-triple formula or verify a standalone result.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: run pinned S641 arithmetic or independently verify a retained answer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/run_wide.py --demo limit --explain
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
"""

import argparse
from contextlib import ExitStack
import json
import re
import sys

import wide_confirm as study
from wide_confirm import w,proof,require,HERE,digest
from run_scale import read_file

CALIBRATION="96e496fe61c181719720de4bd2bed6b0050fb80ca5be720355b815d2dfde75f2"
CONFIRMATION="7075ed4d6bc4d4d36cf8e4cc0b0e7e845ee68d2c56cca0b03795b04be49faa42"
DEMOS=tuple(t for _,t in study.PANEL)
MAX_SOURCE=24*1024**2
MAX_ANSWER=150000


def pins():
    w.b.pin(HERE/"wide_search.json",CALIBRATION)
    record=json.loads(w.b.pin(HERE/"wide_confirm.json",CONFIRMATION))
    for k,v in record["sources"].items():
        w.b.pin(HERE/k,v)
    mode,image=study.choice()
    require(mode==record["mode"] and image==record["images"]["selected"],"Host build")
    return mode,image


def dimacs(data):
    require(len(data)<=MAX_SOURCE,"DIMACS exceeds 24 MiB")
    rows=None
    count=0
    clause=[]
    for line in data.splitlines():
        fields=line.split()
        if not fields or fields[0]==b"c":
            continue
        if rows is None:
            require(len(fields)==4 and fields[:2]==[b"p",b"cnf"] and all(
                re.fullmatch(rb"[0-9]{1,6}",z) for z in fields[2:]),"Expected p cnf header")
            n,m=map(int,fields[2:])
            require(3<=n<=w.N and m<=w.M,"Dimensions")
            rows=w.p.np.empty((m,3),dtype="<i4")
            continue
        for token in fields:
            if token==b"0":
                require(len(clause)==3 and count<m,"Expected a signed triple")
                rows[count]=clause
                count+=1
                clause=[]
            else:
                require(len(clause)<3 and re.fullmatch(rb"-?[1-9][0-9]{0,5}",token),"Bad literal")
                lit=int(token)
                require(abs(lit)<=n and abs(lit) not in map(abs,clause),"Invalid variable")
                clause.append(lit)
    require(rows is not None and not clause and count==m,"Missing clause or terminator")
    return n,rows,151


def answer(pkt,wire):
    result=proof.verify(pkt,wire)
    body=dict(format="S641-native-v1",result=result,receipt=json.loads(wire.splitlines()[1]))
    return json.dumps(body,allow_nan=False,separators=(",",":")).encode("ascii")+b"\n"


def check(pkt,payload):
    require(0<len(payload)<=MAX_ANSWER,"Envelope size")
    obj=json.loads(payload)
    require(type(obj) is dict and type(obj.get("receipt")) is dict,"Missing receipt")
    require(answer(pkt,w.op.seal.frame(obj["receipt"]))==payload,"Changed answer")
    return obj["result"]


def solve(pkt,explain=False):
    proof.problem(pkt)
    mode,expected=pins()
    with ExitStack() as stack:
        engine=w.Native(stack,mode)
        require(engine.image==expected,"Compiler changed. Revalidate this build.")
        wire,ns,allowed,plan=engine.invoke(pkt)
        require(allowed,"Refused body")
        result=answer(pkt,wire)
        if explain:
            info=json.loads(wire.splitlines()[1])
            print(json.dumps(dict(backend="native",bank=expected["sizes"][0],shape=info["shape"],
                  callback_ns=ns,passes=24-sum(k[0] for k in plan),maximum_retained_stream=max(k[1] for k in plan),
                  maximum_escapes=max(k[2] for k in plan)),separators=(",",":")),file=sys.stderr)
        return result


def main():
    parser=argparse.ArgumentParser(description="Standalone native S641 solver and public certificate checker.")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo",choices=DEMOS)
    group.add_argument("--dimacs",metavar="FILE",help="DIMACS signed triples or - for stdin")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--explain",action="store_true")
    mode.add_argument("--verify",metavar="ANSWER",help="Verify a saved answer without searching. Use - for stdin")
    mode.add_argument("--retained",action="store_true",help="Print the published demo answer without repeating the search")
    opt=parser.parse_args()
    try:
        require(__debug__ and not (opt.dimacs=="-" and opt.verify=="-"),"Checks required and one stdin allowed")
        require(not opt.retained or opt.demo,"Only a demo has a retained result")
        if opt.demo:
            index=DEMOS.index(opt.demo)
            pkt=w.packet(*study.formula(index))
        else:
            pkt=w.packet(*dimacs(read_file(opt.dimacs,MAX_SOURCE)))
        if opt.verify is not None:
            result=check(pkt,read_file(opt.verify,MAX_ANSWER))
            print(json.dumps(dict(checked=True,**result),separators=(",",":")))
        elif opt.retained:
            pins()
            known=study.read("wide_confirm")["rows"][index]
            wire=w.op.seal.frame(known["receipt"])
            require(digest(pkt)==known["packet"] and digest(wire)==known["frame"],"Unrecognized demo")
            sys.stdout.buffer.write(answer(pkt,wire))
        else:
            sys.stdout.buffer.write(solve(pkt,opt.explain))
    except (OSError,ValueError,KeyError,TypeError,RecursionError,OverflowError) as err:
        parser.error(str(err))


if __name__=="__main__":
    main()
