"""Stream anonymous gas panels and verify predictions only after commitment.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from flint import acb,arb
import source
from source import need


def disk(d,v):
    return abs(acb(d[0],d[1])-10**10*v)<=d[2]


def grade(report,rows):
    scored = []
    valid = 0
    for ans,(k,p,j,w,tag,v,c,fb) in zip(report["answers"],rows,strict=True):
        need(ans["p"]==p and ans["weight"]==k,"erasure")
        for u in ans["candidates"]:
            z = acb(2*arb(u["exponent"])/(p-1)).exp_pi_i()
            actual = abs(z-{"i":acb(0,1),"I":acb(0,-1),"+":1,"-":-1}[tag[ans["generator"]]])<arb(1)/10
            if actual:
                need(disk(u["unit"],arb(1)/p) and disk(u["returned"],v),"correct branch")
                need(u["viable"],"falsely excluded")
            else:
                need(disk(u["unit"],(-1)**((p-1)//2)) and disk(u["returned"],0),"phase control")
            if w and actual:
                need(not disk(u["returned"],-v),"sign control")
        if ans["verdict"]!="unresolved":
            need(ans["verdict"]==w,"bad verdict")
            valid += 1
        scored.append(dict(source_index=j,sign=w,mask=tag,fallback=fb,**ans))
    return dict(sensor_hash=sha256(Path("read.py").read_bytes()).hexdigest(),
                gas_hash=report["digest"],calls=len(rows)*(2*source.J-1),
                resolved=valid,scale=10**10,records=scored)


def execute():
    rows = source.population()
    digest = sha256()
    # Start only a reader process. Acquisition finishes before the
    # decoder computes any matrix, with a single thread per process.
    with subprocess.Popen([sys.executable,"-B","-O","-W","error","read.py"],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as reader:
        for record in source.gas(rows):
            line = (json.dumps(record,separators=(",",":"))+"\n").encode()
            digest.update(line)
            reader.stdin.write(line)
        reader.stdin.close()
        print("Gas panel sealed",digest.hexdigest(),flush=True)
        raw = reader.stdout.read()
        need(reader.wait()==0,"reader failed")
    report = json.loads(raw)
    need(report["digest"]==digest.hexdigest(),"bytes in transit")
    return grade(report,rows)


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = execute()
    path = Path("score.json")
    if sys.argv[1:]:
        need(data==json.loads(path.read_bytes()),"drift")
    else:
        with path.open("x") as out:
            print(json.dumps(data,indent=1),file=out)
    print(data["resolved"],"of",len(data["records"]),"resolved,",data["calls"],"complex readings")
