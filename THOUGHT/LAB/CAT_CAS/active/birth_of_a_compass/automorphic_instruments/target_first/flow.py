"""Run in separate processes and write decisions before revealing the next packet.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: challenge rival primitive bases before paying for another observation
OFF-FRAME: scalar reflection bound, three character options, level-one eigenform and arbitrary reflected copies
"""
import sys,json
from pathlib import Path
from functools import cache
from hashlib import sha256
from flint import ctx,arb,acb,arb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"blind_reflection"))
import reader
from observe import guard,read,save,height,need
ctx.prec=224

import subprocess

cmd=[sys.executable,"-B","-O","-W","error"]
check="--check" in sys.argv[2:]


def seal(name,files):
    save(name,{f:sha256(Path(f).read_bytes()).hexdigest() for f in files},check)


def invoke(name,payload):
    reply=subprocess.run(cmd+[name+".py"],input=json.dumps(payload),capture_output=True,text=True)
    if reply.returncode:
        raise ValueError(reply.stderr[:2000])
    return json.loads(reply.stdout)


def ask(pipe,queries):
    pipe.stdin.write(json.dumps(queries)+"\n")
    pipe.stdin.flush()
    return json.loads(pipe.stdout.readline())


def opening(pipe):
    a=ask(pipe,[[[p,j] for p in (17,13) for j in range(3)]]*112)
    tape=[[[17,x[:3]],[13,x[3:]]] for x in a]
    states=invoke("clock",tape)
    save("choice",states,check)
    need(all(t["ask"] for t in states),"unresolved choice")
    b=ask(pipe,[[[t["ask"],j] for j in range(3)] for t in states])
    for state,row,packet in zip(states,tape,b,strict=True):
        row.append([state["ask"],packet])
    save("gas",tape,check)
    laws=invoke("clock",tape)
    save("laws",laws,check)
    print("laws",sum(t["law"] is not None for t in laws),flush=True)


def play(pipe):
    tapes=[[[p,j,v] for p,packet in row for j,v in enumerate(packet)] for row in read("gas")]
    state=read("laws")
    for rnd in range(5):
        result=invoke("predict",[[s["law"],row,rnd] for s,row in zip(state,tapes,strict=True)])
        save("round"+str(rnd),result,check)
        questions=[[z["ask"]] if "ask" in z else [] for z in result]
        print(rnd,"answered",sum("answer" in z for z in result),"challenges",sum(map(len,questions)),flush=True)
        if not any(questions):
            save("final",result,check)
            return
        replies=ask(pipe,questions)
        save("reply"+str(rnd),replies,check)
        for row,q,values in zip(tapes,questions,replies,strict=True):
            row.extend([[p,j,v] for (p,j),v in zip(q,values,strict=True)])
    raise ValueError("budget")


def control(pipe):
    need(Path("final.json").exists(),"unsealed")
    raw=ask(pipe,[[[3,j] for j in range(3)]]*112)
    fixed=[row[:2]+[[3,z]] for row,z in zip(read("gas"),raw,strict=True)]
    save("fixed",dict(raw=raw,laws=invoke("clock",fixed)),check)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="opening":
        seal("pins",["flow.py","clock.py","PLAN.md","oracle.py","../blind_reflection/reader.py","../two_masks/observe.py"])
        if not check:
            subprocess.run(cmd+["oracle.py","init"],check=True)
    if op=="play":
        seal("policy",["predict.py","../blind_reflection/infer.py","gas.json","laws.json"])
    with subprocess.Popen(cmd+["oracle.py"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as pipe:
        dict(opening=opening,play=play,control=control)[op](pipe)
    need(pipe.returncode==0,"oracle")
