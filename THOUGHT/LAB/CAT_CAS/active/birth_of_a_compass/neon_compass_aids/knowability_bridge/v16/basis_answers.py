"""Check the public runner on complete cubes, SAT and empty formulas.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: bind the packet, witness, raw fallback and answer status at the receiver
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/basis_answers.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
from pathlib import Path

import run_basis as runner
from run_basis import g,z,HERE,digest,require


def rejected(job,answer):
    try:
        runner.check(job,answer)
    except (ValueError,KeyError,TypeError):
        return
    raise ValueError("Bad receipt accepted")


def run():
    expected=runner.pins()
    rows=[]
    with ExitStack() as stack:
        engines={k:z.Candidate(stack,k,change=g.harden) for k in g.CHECKED}
        for method,e in engines.items():
            require(e.info==expected[method],"Runner image")
        for code in z.CODES:
            jobs=[runner.demo(code),runner.dimacs(b"p cnf 3 0\n",code),
                  runner.dimacs(b"c planted\np cnf 4 2\n1 -2 3 0\n4 1 -3 0\n",code)]
            for i,job in enumerate(jobs):
                results=[e.invoke(job)[0] for e in engines.values()]
                require(results[0]==results[1],"Output drift")
                msg=json.loads(results[0][0].splitlines()[1])
                answer=runner.envelope(job,msg)
                info=runner.check(job,answer)
                require(info["violations"]==(0 if i else 346) and info["status"]==("SAT" if i else "UNKNOWN"),
                        "Score or status")
                fields=dict(final_unsat=msg["final_unsat"]+1,witness="2"*len(info["witness"]),
                            initrd_sha256="0"*64,raw_fallback=not msg.get("raw_fallback"),
                            solved_rk=100,sha_tape_before="1"*64,tape_restored_exact=1,m_clauses=-1)
                if code==40:
                    fields.update(minted_capsule_hex="00"*224,parent_seal_sha256="0"*64,solved=1)
                elif code==29:
                    fields.update(use_sky_softsign=not msg["use_sky_softsign"])
                for key,value in fields.items():
                    bad=dict(msg,**{key:value})
                    try:
                        runner.validate(job,bad)
                    except (ValueError,KeyError,TypeError):
                        continue
                    raise ValueError("Changed "+key+" accepted")
                rejected(jobs[(i+1)%3],answer)
                rejected(job,answer+b" ")
                rejected(job,answer.replace(b'"status":',b'"status":"UNKNOWN","status":',1))
                rows.append(dict(code=code,kind=i,receipt=digest(answer),result=info,fields=list(fields)))
    files=(Path(__file__),HERE/"run_basis.py",HERE/"run_scale.py",HERE/"check_basis.json")
    return dict(rows=rows,sources={p.name:digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
