"""Collect anonymous predictions. Grade in a separate invocation.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind transfer to holomorphic cusp forms
OFF-FRAME: theory with supplied leading cusp model, normalization and two candidate transports
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from flint import ctx

from source import family,need,phase,profile

PINS = {"observer.py":"4e7dd4aa971c98f604d535a8f0180e617138bf892e554444b8c15500b8b88169",
        "PLAN.md":"6df5fe65ccfb9334867f0b46781cd296a2fb66f92ddb4c5cec95f691538d803b"}


def request(p,values):
    p.stdin.write(" ".join(map(str,values))+"\n")
    p.stdin.flush()
    return list(map(int,p.stdout.readline().split()))


def trial(case):
    initial,values = profile(case)
    cmd = [sys.executable,"-I","-S","-B","-O","-W","error","observer.py"]
    with subprocess.Popen(cmd,env={},stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
        first = request(p,initial)
        need(len(first)==3 and 0<=first[2]<6,"request")
        answer = phase(values[first[2]])
        second = request(p,answer)
        need(p.wait(timeout=5)==0 and len(second)==3 and not p.stdout.read(),"response")
    return dict(logs=initial,first=first,unit=answer,second=second)


def run():
    ctx.prec,ctx.threads = 384,1
    for name,digest in PINS.items():
        need(sha256(Path(name).read_bytes()).hexdigest()==digest,name)
    return dict(pins=PINS,records=[trial(case) for case in family()])


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = run()
    if sys.argv[1:]:
        need(data==json.loads(Path("predictions.json").read_bytes()),"drift")
        print(len(data["records"]),"isolated transcripts replayed")
    else:
        with Path("predictions.json").open("x") as out:
            print(json.dumps(data,indent=1),file=out)
