"""Verify every residue response on a new stream of the same committed bytes.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types
"""
import json
from pathlib import Path
from hashlib import sha256
import subprocess
import sys
from flint import acb
import source
from source import need
from run import disk


def verify():
    population = source.population()
    prior = json.loads(Path("score.json").read_bytes())
    digest = sha256()
    with subprocess.Popen([sys.executable,"-B","-O","-W","error","ray.py"],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        for record in source.gas(population):
            line = (json.dumps(record,separators=(",",":"))+"\n").encode()
            digest.update(line)
            proc.stdin.write(line)
        proc.stdin.close()
        data = proc.stdout.read()
        need(proc.wait()==0,"ray decoder")
    result = json.loads(data)
    need(result["digest"]==digest.hexdigest()==prior["gas_hash"],"changed data")
    phase = {"+":acb(1),"-":acb(-1),"i":acb(0,1),"I":acb(0,-1)}
    for (k,p,j,w,tag,expected,*_),rec in zip(population,result["answers"],strict=True):
        need(k==rec["k"] and p==rec["p"] and len(rec["classes"])==p-1,"coverage")
        need(w==rec["first"],"class one")
        for r,t in enumerate(rec["classes"],1):
            need(disk(t,expected*phase[tag[r]]),"residue response")
            need(t[2]*512<10**10,"radius")
            matches = [a for a,q in phase.items() if
                       abs(acb(*t[:2])-q*acb(*rec["classes"][0][:2]))<=t[2]+rec["classes"][0][2]]
            need(matches==[tag[r]],"phase ratio")
    return result


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = verify()
    path = Path("rays.json")
    if sys.argv[1:]:
        need(data==json.loads(path.read_bytes()),"ray drift")
    else:
        with path.open("x") as out:
            print(json.dumps(data,indent=1),file=out)
    print(len(data["answers"]),sum(len(r["classes"]) for r in data["answers"]),
          max(t[2] for r in data["answers"] for t in r["classes"]))
