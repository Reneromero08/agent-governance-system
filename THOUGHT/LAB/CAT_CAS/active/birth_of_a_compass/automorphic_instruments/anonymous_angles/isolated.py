"""Stricter post-score bypass test on the target's three channels alone.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
import subprocess
tape=load("gas")
forecasts=load("forecast")["sets"]
values=load("predicted")["rows"]
out=[]
for i,(f,v) in enumerate(zip(forecasts,values)):
    need(f["order"]==v["order"],"order")
    keep=sorted(f["order"])
    short=dict(tape,samples=[tape["samples"][j] for j in keep])
    proc=subprocess.run([sys.executable,"-B","-O","-W","error","reader_pipe.py"],
        text=True,input=json.dumps(short),capture_output=True,timeout=80)
    need(proc.returncode==0,proc.stderr)
    a,b=json.loads(proc.stdout)
    both=[]
    for res,target in [(a["sets"],f),(b["rows"],v)]:
        for item in res:
            item["order"]=[keep[j] for j in item["order"]]
        both.append(res==[target])
    out.append(dict(keep=keep,identical=both))
save("isolated",out)
print("three channels sufficient",sum(all(r["identical"]) for r in out),"/",len(out))
