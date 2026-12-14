"""Rebuild Reader 37, rerun the holdouts and replay every construction check.

FRAME: calibration
CONSTRUCTION INPUTS: separate training subprocess, immutable weights and new raw proofs
VERIFICATION INPUTS: independent replay of every claim and a sealed comparison
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def crossing(mode):
    from lift_fifth import generate
    from nested import check_nested
    from circuit import machine
    from formal_lift import certify
    from evaluate_ops import frozen, MODEL
    from installation import seal,source
    from relations import need

    code = frozen()
    raw = json.loads(subprocess.check_output([sys.executable,"-B","raw_matches.py"],
                                            cwd=ROOT,input=json.dumps(code),text=True))
    for name,t in raw.items():
        print(name,"stalled",t["stalled"],"proof lengths",[i["raw"] for i in t["trace"]],
              "trials",t.get("trials"),flush=True)
    need(not raw["learned"]["stalled"], "no recovered map")
    result = generate(code,raw["learned"]["trace"][-1]["start"])
    best = result["searches"]["revised"]
    exact = check_nested(best["basis"])
    cols = best["cols"]
    physical = machine(result["solution"],cols,best["width"])
    print(physical["evidence"],flush=True)
    cert = certify(cols,result["solution"]["polys"],mode)
    print(cert["status"],cert["sha256"],flush=True)
    inputs = source("run.py","raw_matches.py","lift_fifth.py","nested.py","boolean_tables.py",
                    "circuit.py","execute.cpp","formal_lift.py","Columns.lean","Thirteen.lean")
    seal("thirteen.holo",mode,dict(model=MODEL,raw=raw,lift=result,extensions=exact,
                                   circuit=physical,lean=cert,sources=inputs))


def main():
    if sys.flags.optimize or sys.argv[1:] not in (["check"],["record"],["circuit"]):
        raise SystemExit("Use python -B run.py check, record or circuit")
    mode = sys.argv[1]
    if mode=="check":
        for name in ("train_ops.py","evaluate_ops.py"):
            subprocess.run([sys.executable,"-B","-u",name,mode],check=True,cwd=ROOT)
    crossing("record" if mode=="record" else "check")


if __name__=="__main__":
    main()
