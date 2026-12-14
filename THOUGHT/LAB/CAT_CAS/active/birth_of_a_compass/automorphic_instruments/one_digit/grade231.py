"""Check all calibrated estimates against fresh local characters and archived cosine intervals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""


from hashlib import sha256
import json
import subprocess

from flint import arb,acb,ctx

from drift231 import CAP,error,UNIT
from panel231 import GRID
from peel227 import HERE,digest,encoded,lock,mode,need,save

SRC = ("grade230.json","POSITION_PLAN231.md","blind231.json","panel231.json","panel231.py",
       "drift231.py","drift231.json","angular229.py","peel227.py")


def fresh(seed):
    rows = []
    # Closed form in polar coordinates, with no lattice or wave evaluation.
    for j in range(48):
        h = sha256(bytes.fromhex(seed)+j.to_bytes(1,"big")).hexdigest()
        power = 196+4*j
        s = arb(int(h[:4],16)%4096+1)/32
        row = []
        for z in (acb(1,1),acb(2,1),acb(2,-1)):
            x = 2*UNIT*(power*z.arg()+s*abs(z).log()).cos()
            row.append([int(x.lower().floor().unique_fmpz()),int(x.upper().ceil().unique_fmpz())])
        rows.append(row)
    return rows


def reference(seed):
    even = json.loads(lock("grade230.json"))
    need(even["scale"]==UNIT,"Units")
    primary = [r["bounds"] for r in even["rows"]]
    return dict(primary=primary,conjugate=[[d,b,a] for d,a,b in primary],fresh=fresh(seed))


def box_estimate(budget,design,block):
    rate = dict(clean=0,common=GRID[design][0],jitter=GRID[design][1],contrast=1000000)[block]
    return error(budget,rate,"independent" if block=="jitter" else "common")


def evaluate(trials,ref,bounds,n):
    # Each coordinate counts once over the full perturbation block.
    status = dict(hit=0,miss=0,open=0)
    worst = [[-1] for _ in range(3)]
    misses,above,unclear = [],[],[]
    for j,(group,truth) in enumerate(zip(trials,ref,strict=True)):
        need(len(group)==n and len(truth)==3 and all(len(v)==3 for v in group),"Shape")
        for k,(lo,hi) in enumerate(truth):
            need(lo<=hi,"Box")
            far,arm = max((max(abs(v[k]-lo),abs(v[k]-hi)),i) for i,v in enumerate(group))
            near = max(max(v[k]-hi,lo-v[k],0) for v in group)
            worst[k] = max(worst[k],[far,j,arm])
            if far>bounds[k]:
                above.append([j,k])
            if far<=CAP:
                status["hit"] += 1
            elif near>CAP:
                status["miss"] += 1
                misses.append([j,k])
            else:
                status["open"] += 1
                unclear.append([j,k])
    return dict(**status,misses=misses,unclear=unclear,above=above,worst=worst,bounds=bounds,n=n)


def score(pred,refs,tables):
    out = {}
    for key in GRID:
        out[key] = {}
        for label,truth in refs.items():
            counts = dict(clean=1,common=4,jitter=4 if key=="neon" else 32,contrast=2)
            details = {}
            for block,n in counts.items():
                bounds = box_estimate(tables[key],key,block)
                v = evaluate(pred[key][label][block],truth,bounds,n)
                details[block] = v
            out[key][label] = details
            print(key,label,[(b,v["hit"],v["open"],max(v["worst"])[0]/UNIT,len(v["above"]))
                             for b,v in details.items()])
    return out


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {f:digest(lock(f)) for f in SRC}
    src["grade231.py"] = digest((HERE/"grade231.py").read_bytes())
    packet,blind,budget = (json.loads(lock(f)) for f in ("panel231.json","blind231.json","drift231.json"))
    need(blind["unit"]==budget["units"]==UNIT and
         blind["inputs"]["panel231.json"]==src["panel231.json"],"Seal")
    if write:
        seed = subprocess.check_output(["git","log","-1","--format=%H","--diff-filter=A",
                                        "--","POSITION_PLAN231.md"],cwd=HERE,text=True).strip()
        need(packet["seed"]==seed,"Sample seed")
    refs = reference(packet["seed"])
    results = score(blind["predictions"],refs,budget["tables"])
    save("grade231.json",encoded(dict(inputs=src,unit=UNIT,refs=refs,results=results)),write)


if __name__=="__main__":
    run(mode())
