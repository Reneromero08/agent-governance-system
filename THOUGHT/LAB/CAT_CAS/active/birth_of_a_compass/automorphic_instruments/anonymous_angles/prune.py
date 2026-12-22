"""Leave both hidden constituents entirely outside all observations.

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
K=load("key")
G=load("gas")
base=load("forecast")["sets"]
fore=load("predicted")["rows"]
def test(row):
    i=row["order"][0]
    d,m,h,k=K[i]
    targets={m-4*h,m+4*h}
    omit=[u for u,(e,r,s,j) in enumerate(K) if d==e and targets.intersection([r-s*j,r+s*j])]
    keep=[u for u in range(len(K)) if u not in omit]
    tape=dict(G,samples=[G["samples"][u] for u in keep])
    data=subprocess.run([sys.executable,"-B","-O","-W","error","reader_pipe.py"],
                        text=True,input=json.dumps(tape),capture_output=True,timeout=80)
    need(data.returncode==0,data.stderr)
    a,b=json.loads(data.stdout)
    def match(seq,expected):
        for v in seq:
            v["order"]=[keep[x] for x in v["order"]]
        return seq.count(expected)==1
    same1=match(a["sets"],next(u for u in base if row["order"]==u["order"]))
    same2=match(b["rows"],row)
    print(i,omit,same1,same2,flush=True)
    return dict(first=i,omitted=omit,local=same1,global_match=same2)
save("pruned",[test(r) for r in fore])
