"""Pipe anonymous observations only. No key access by controller or readers.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale
"""
import sys,subprocess,json
from pathlib import Path
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import need,save,read

cmd=[sys.executable,"-B","-O","-W","error"]
check=sys.argv[1:]==["--check"]
need(check or not sys.argv[1:],"arguments")


def invoke(script,payload,*args):
    out=subprocess.run(cmd+[script+".py",*args],input=json.dumps(payload),
                       capture_output=True,text=True)
    if out.returncode:
        raise ValueError(out.stderr[:1800])
    return json.loads(out.stdout)


def run(pipe):
    def ask(bank):
        pipe.stdin.write(json.dumps(bank)+"\n")
        pipe.stdin.flush()
        return json.loads(pipe.stdout.readline())
    clocks=[[] for _ in range(60)]
    for _ in range(5):
        state=invoke("reader",clocks)
        if all("law" in s for s in state):
            break
        wants=[[2,3,5] if not c else ([s["ask"]] if "ask" in s else []) for c,s in zip(clocks,state)]
        need(any(wants),"unresolved")
        answers=ask([[[p,j,1] for p in mask for j in range(3)] for mask in wants])
        for c,ps,reply in zip(clocks,wants,answers,strict=True):
            c.extend([[p,reply[3*i:3*i+3]] for i,p in enumerate(ps)])
        print("prefix",max(map(len,clocks)),"active",sum(map(bool,wants)),flush=True)
    laws=invoke("reader",clocks)
    save("transcript",dict(clocks=clocks,laws=laws),check)
    need(all("law" in s for s in laws),"abstention")
    extra=ask([[[s["clean"],j,1] for j in (3,4)] for s in laws])
    save("extra",extra,check)
    local=invoke("infer",list(zip(laws,clocks,extra,strict=True)),"local")
    save("local",local,check)
    print("bases resolved",len(local),flush=True)
    angles=ask([v["request"] for v in local])
    save("angles",angles,check)
    predictions=invoke("infer",list(zip(local,angles,strict=True)),"solve")
    save("predictions",predictions,check)
    print("predicted",len(predictions),flush=True)


if __name__=="__main__":
    pins={name:sha256(Path(name).read_bytes()).hexdigest() for name in
          ["PLAN.md","reader.py","infer.py","emit.py","flow.py","../two_masks/observe.py","../two_masks/factor.py"]}
    save("pins",pins,check)
    if not check:
        subprocess.run(cmd+["emit.py","init"],check=True)
    with subprocess.Popen(cmd+["emit.py"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        run(proc)
    need(proc.returncode==0,"source")
