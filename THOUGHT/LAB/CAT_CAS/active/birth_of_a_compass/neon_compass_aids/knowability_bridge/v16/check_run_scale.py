"""Exercise DIMACS parsing, canonical envelopes and independent OP63 verification.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reject ambiguous formulas, stale proofs and reversed status claims
BRANCH_STATUS: OPEN
OFF_MOONSHOT: public proof readout
CARRIER: catalytic_tape
GEOMETRY: original 4096-word arrays and both explicit solver tails
TAPE-NATIVE LOOP: verify closures and check SAT or eight original clauses against each supplied formula
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_run_scale.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

import json
from pathlib import Path

import run_scale as r
from run_scale import require,HERE,digest,b


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise ValueError("Bad input accepted")


def run():
    n,rows=r.dimacs(b"c two clauses\np cnf 4 2\n1 -2\n3 0 2 3 4 0\n")
    require(n==4 and rows.tolist()==[[1,-2,3],[2,3,4]],"Clause delimiters")
    pkt=b.packet(n,rows,r.SEED)
    answer=r.solve(pkt)
    result=r.check(pkt,answer)
    require(result["status"]=="SAT" and result["violations"]==0,"DIMACS answer")
    invalid=[b"",b"p cnf 2 0",b"p cnf 32768 0",b"p cnf 4 33283",b"p cnf 4 0\np cnf 4 0",
             b"p cnf 4 1\n1 2 3",b"p cnf 4 1\n1 2 3 4 0",b"p cnf 4 1\n1 2 -1 0",b"p cnf 3 1\n1 2 4 0",
             b"p cnf 3 1\n1 2 0",b"p cnf 3 1\n1 2 3 0 0",b"p cnf 3 1\n1 2 +3 0",
             b"p cnf 4 1\n1 2 -32768 0",b"\xff",b" "*(r.MAX_FORMULA+1)]
    for raw in invalid:
        reject(r.dimacs,raw)
    altered=[answer[:-1],answer+b"x",answer.replace(b'"SAT"',b'"UNSAT"'),
             answer.replace(b'"status":"SAT"',b'"status":"UNKNOWN","status":"SAT"'),
             answer.replace(b'"violations":0',b'"violations":1'),b"{}",b"[*",b"a"*(r.MAX_REPLY+1)]
    for data in altered:
        reject(r.check,pkt,data)
    reject(r.check,b.packet(n,rows,r.SEED+1),answer)
    reject(r.check,b.packet(n,rows[::-1].copy(),r.SEED),answer)
    outputs={}
    for demo,label in zip(r.DEMOS,("SAT","UNSAT","UNKNOWN","SAT"),strict=True):
        case=b.packet(*r.example(demo))
        reply=r.solve(case)
        result=r.check(case,reply)
        require(result["status"]==label,"Demo "+demo)
        outputs[demo]=dict(input=digest(case),answer=digest(reply),**result)
    files=(Path(__file__),HERE/"run_scale.py",HERE/"scale_frontier.json")
    return dict(backend="Host only",examples=outputs,formula_refusals=len(invalid),answer_refusals=len(altered)+2,
                signed_triples=digest(answer),sources={f.name:digest(f.read_bytes()) for f in files})


if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
