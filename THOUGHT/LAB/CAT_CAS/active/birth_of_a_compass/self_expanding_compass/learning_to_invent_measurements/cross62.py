"""Separate new proposal misses from measurement limits on the 19-site trial.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: all compatible interventions, already scored 19-site wirings, reflected frames, exact forecasts and work counts
CARRIER: catalytic_tape
REPRO: python -B cross62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign changes, capped three-site measurements and small enumerated games
"""
from math import comb
from pathlib import Path
import os
import subprocess
import sys
from source62 import HERE,require,seal,fetch,hashes
from transfer62 import input_files,N,M,K,topology,wiring

AUDIT = "5606669a5dce65038a9516694d82c1e6668d6a587cbf9f5ca5dc188fef33235f"
TRIAL = "e095cfc9f2a1e5e1b824e4567facdc0d76522572c8af0a0bf6b245448a336724"


def run(mode):
    audit,a = fetch("audit62")
    scores,k = fetch("transfer62")
    plans,key = fetch("forecast62")
    require(a==AUDIT and k==TRIAL and scores["source"]==key and plans["inputs"]==input_files() and
            audit["files"]==hashes("angles62.cpp","audit62.py"),"lineage")
    gen = topology()
    data = []
    for i,(y,h,rows) in enumerate(plans["rows"]):
        wire = wiring(gen,N,M,12,62726100+i)
        data.append(" ".join(map(str,[i,N,M,K,len(wire),y,*wire])))
    # Reuse exactly the earlier search, changing only the input size guard
    # for this panel. No additional source copy or change to its receipt.
    src = (HERE/"angles62.cpp").read_text()
    guard = "n!=17 || m!=9 || k!=5 || total!=33"
    require(src.count(guard)==1,"unexpected guard")
    src = src.replace(guard,"n!=19 || m!=10 || k!=5 || total!=34")
    scratch = Path(os.environ["AGS_LAB_SCRATCH"]).resolve(strict=True)
    exe = scratch/("cross62-"+str(os.getpid()))
    require(not exe.exists(),"collision")
    subprocess.run(["g++","-O3","-std=c++20","-march=native","-Wall","-Wextra","-Werror",
                    "-x","c++","-","-o",str(exe)],input=src,text=True,check=True)
    result = subprocess.run([str(exe)],input="\n".join(data)+"\n",text=True,check=True,capture_output=True)
    rows = [list(map(int,r.split())) for r in result.stdout.splitlines()]
    for j,(row,(size,rec)) in enumerate(zip(rows,scores["scores"],strict=True)):
        i,h,count,answer,pairs,*_ = row
        require((i,h,count)==(j,size,935) and (answer or pairs==comb(count,2)),"incomplete")
        require(answer or all(not rec[b]["solved"] for b in rec if b not in ("four","five")),"false negative")
        if not rec["learn"]["solved"]:
            print("residual",row)
    print("possible",sum(r[3] for r in rows))
    seal("cross62",dict(trial=k,audit=a,files=hashes("cross62.py"),checks=rows),mode)


if __name__=="__main__":
    run(sys.argv[1])
