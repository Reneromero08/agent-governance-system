"""Complete full-rank increments into a six-call reversible machine.

FRAME: calibration
CONSTRUCTION INPUTS: five generated shift blocks and their polynomial readouts
VERIFICATION INPUTS: every dirty loan, input, initial output and gate state
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from random import Random
import json
from pathlib import Path
import os
import subprocess
from relations import basis,need

ROOT = Path(__file__).resolve().parent


def machine(solution,cols,s,m=5):
    rng = Random(37055991)
    eye = [1<<j for j in range(s)]
    need(cols[:m]==eye[:m],"first shift")
    live = [eye]
    for j in range(1,m):
        for attempt in range(10000):
            mat = cols[j*m:j*m+m]+[rng.randrange(1<<s) for _ in range(s-m)]
            diff = [a^b for a,b in zip(live[-1],mat)]
            if len(basis(diff))==s and (j<m-1 or len(basis(mat))==s):
                live.append(mat)
                break
        else:
            raise ValueError("completion failure")
    dead = [eye,[0]*s,eye,[0]*s,live[-1]]
    terms = solution["polys"]
    data = [s,m]+sum(dead+live,[])+sum(([len(row)]+row for row in terms),[])
    tmp = Path(os.environ["TMPDIR"]).resolve(strict=True)
    fs = subprocess.check_output(["findmnt","-n","-T",str(tmp),"-o","FSTYPE"],text=True).strip()
    need(fs not in ("","tmpfs","ramfs"),"use managed disk Scratch")
    exe = tmp/("circuit37-"+str(os.getpid()))
    need(not exe.exists(),"existing binary")
    subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-pedantic",
                    str(ROOT/"execute.cpp"),"-lcrypto","-o",str(exe)],check=True)
    evidence = json.loads(subprocess.check_output([str(exe)], input=" ".join(map(str,data)),
                                                 text=True))
    need(evidence["runs"]==2<<(2*s) and evidence["gates"]==7<<(2*s-m) and
         evidence["wrong_drop"] and evidence["wrong_restore"] and
         evidence["sha256"]==evidence["before"],"bad circuit")
    return dict(live=live,dead=dead,evidence=evidence)
