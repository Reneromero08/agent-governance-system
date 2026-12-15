"""Check every 17-site classification with a separate integer dot-product solver.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: all compatible interventions, the locked finite families, reflected frames, exact forecasts and work counts
CARRIER: catalytic_tape
REPRO: python -B audit62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign changes, capped three-site measurements and small enumerated games
"""
from math import comb
import os
from pathlib import Path
import subprocess
import sys
from source62 import HERE,require,fetch,hashes,seal
from relative62 import topology,wiring
from blind62 import sources
from capacity62 import BLIND
from ceiling62 import CAP

LIMIT = "a3330dae581df3230590728506936f3bdf2e35864b4f58837cd0be93de8ae18d"


def run(mode):
    plan,pk = fetch("plans62")
    outcome,bk = fetch("blind62")
    cap,tag = fetch("capacity62")
    end,edge = fetch("ceiling62")
    require(plan["sources"]==sources() and pk==outcome["source"] and bk==BLIND==cap["prior"]
            and tag==CAP==end["parent"] and edge==LIMIT,"history")
    gen = topology()
    lines = []
    for j,(y,h,trees) in enumerate(plan["cases"]):
        wire = wiring(gen,17,9,12,62634100+j)
        lines.append(" ".join(map(str,[j,17,9,5,len(wire),y,*wire])))
    # Compile only to the launcher-supplied managed disk payload.
    scratch = Path(os.environ["AGS_LAB_SCRATCH"]).resolve(strict=True)
    src = HERE/"angles62.cpp"
    inputs = hashes(src.name,"audit62.py")
    exe = scratch/("angles62-"+inputs[src.name][:16]+"-"+str(os.getpid()))
    require(not exe.exists(),"scratch collision")
    subprocess.run(["g++","-O3","-std=c++20","-march=native","-Wall","-Wextra","-Werror",
                    str(src),"-o",str(exe)],check=True)
    proc = subprocess.run([str(exe)],input="\n".join(lines)+"\n",text=True,check=True,capture_output=True)
    rows = [list(map(int,r.split())) for r in proc.stdout.splitlines()]
    solved = []
    for i,(r,case) in enumerate(zip(rows,cap["records"],strict=True)):
        j,h,n,answer,count,*_ = r
        require((i,case[0],647)==(j,h,n) and (answer or count==comb(647,2)),"incomplete")
        predicted = bool(case[1]["learn"]["tree"])
        if not predicted and h<=36:
            failed = next(a for a in end["cases"] if a["index"]==i)
            predicted = bool(failed["learn"]["at"] or failed["other"]["at"])
        require(predicted==answer,("disagreement",i))
        if answer:
            solved.append(i)
        else:
            print("blocked",r)
    print("certified",len(solved),"of",len(rows))
    seal("audit62",dict(source=edge,files=inputs,checks=rows),mode)


if __name__=="__main__":
    run(sys.argv[1])
