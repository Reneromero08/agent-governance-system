"""Map anonymous commands back to actual sockets. No known rival or live verdict.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
import json
import subprocess
import sys
from bench276 import rig
from peel227 import need, lock, save, mode
from grade275 import read


def decode(data,s):
    ids = [j for j,(_,a,_,k) in enumerate(data["taps"]) if a==3 and k>=0]
    need(len(ids)==52 and [data["taps"][i][0] for i in ids]==[7]*26+[8]*26,"socket order")
    l,r,_,order = rig()
    need(s["lift"]==1 and s["rank"]==51 and s["equivalent"]==52,"learner")
    need(set(s["support"])==set(order[-2:]),"unexpected calibration")
    controls = []
    for a in s["actions"]:
        i,j = divmod(a,len(ids))
        need(l[i]==r[j],"not a pure gain row")
        controls.append([a,ids[l[i]]])
    return ids,controls


def synth():
    data = read("taps")
    s = json.loads(lock("symmetry276.json"))
    ids,controls = decode(data,s)
    forecast = dict(scale=data["scale"],single=data["single"])
    payload = json.dumps(dict(data=forecast,ids=ids,controls=controls)).encode()
    return subprocess.check_output([sys.executable,"-B","-I","design276.py"],input=payload)


if __name__=="__main__":
    create = mode()
    raw = synth()
    print(json.loads(raw))
    save("design276.json",raw,create)
