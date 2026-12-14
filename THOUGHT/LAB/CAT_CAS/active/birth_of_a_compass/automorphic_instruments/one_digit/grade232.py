"""Check all ordered coefficients against held-out characters and conditional even-sector intervals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
from hashlib import sha256
from flint import arb,acb,ctx
from peel227 import HERE,digest,encoded,lock,mode,need,save

REG = "78592769890b8c29b9770b46692c285b5fff9f18"
UNIT = 10**12
LIMIT = 30000000000
SRC = ("panel232.json","blind232.json","bound232.json","BAND_PLAN232.md",
       "grade230.json","peel227.py")


def truth(seed):
    # Evaluate the two local twists analytically, independent of the lattice sum.
    fresh = []
    for j in range(48):
        h = sha256(bytes.fromhex(seed)+bytes([j])).hexdigest()
        power = 388+4*j
        freq = arb(int(h[:4],16)%4096+1)/32
        triple = []
        for z in (acb(1,1),acb(2,1),acb(2,-1)):
            a = 2*UNIT*(power*z.arg()+freq*abs(z).log()).cos()
            triple.append([int(a.lower().floor().unique_fmpz()),int(a.upper().ceil().unique_fmpz())])
        fresh.append(triple)
    saved = json.loads(lock("grade230.json"))
    need(saved["scale"]==UNIT,"Reference unit")
    primary = [r["bounds"] for r in saved["rows"]]
    return dict(fresh=fresh,primary=primary,conjugate=[[d,b,a] for d,a,b in primary])


def compare(v,ref,upper):
    # One count per coordinate. A single miss in a perturbation block fails it.
    counts = [0,0,0]
    worst = [[-1] for _ in range(3)]
    outside,miss,unclear = [],[],[]
    for j,(trial,target) in enumerate(zip(v,ref,strict=True)):
        need(len(trial) in (1,5) and all(len(g)==3 for g in trial) and len(target)==3,"Shape")
        for k,(lo,hi) in enumerate(target):
            need(lo<=hi,"Reversed box")
            far,i = max((max(g[k]-lo,hi-g[k]),i) for i,g in enumerate(trial))
            near = max(max(g[k]-hi,lo-g[k],0) for g in trial)
            worst[k] = max(worst[k],[far,j,i])
            if upper and far>upper[k]:
                outside.append([j,k])
            if far<=LIMIT:
                counts[k] += 1
            elif near>LIMIT:
                miss.append([j,k])
            else:
                unclear.append([j,k])
    return dict(hits=counts,total=sum(counts),peak=worst,above=outside,miss=miss,open=unclear)


def score(samples,ref,upper):
    need(all(len(r)==6 for r in samples),"Conditions")
    swapped = [[d,b,a] for d,a,b in ref]
    reversed_rows = [[v[5]] for v in samples]
    gap = max(abs(v[0][k]-v[5][3-k]) for v in samples for k in (1,2))
    return dict(clean=compare([[v[0]] for v in samples],ref,upper),
                calibrated=compare([v[:5] for v in samples],ref,upper),
                reversed=compare(reversed_rows,ref,None),
                exchanged=compare(reversed_rows,swapped,upper),swap_gap=gap)


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {k:digest(lock(k)) for k in SRC}
    src["grade232.py"] = digest((HERE/"grade232.py").read_bytes())
    panel,pred,bounds = [json.loads(lock(k)) for k in SRC[:3]]
    need(panel["seed"]==REG and pred["inputs"]["panel232.json"]==src["panel232.json"],"Plan")
    need(pred["unit"]==UNIT and pred["variants"]==["clean","a+","a-","b+","b-","reverse"],"Arms")
    need(bounds["unit"]==10**18 and set(pred["predictions"])=={"18","23","99","343"},"Designs")
    refs = truth(REG)
    results = {}
    for table in bounds["rows"]:
        f = table["upper"]
        key = str(f["cap"])
        if key not in pred["predictions"]:
            continue
        split = f["history"][-1]
        # A reported integer tick must lie within the real bound plus one tick.
        b = [x//10**6+1 for x in (f["ram"],split,split)]
        results[key] = {}
        for group,r in refs.items():
            block = score(pred["predictions"][key][group],r,b)
            results[key][group] = block
            print(key,group,[(block[k]["total"],max(block[k]["peak"])[0]/UNIT)
                            for k in ("clean","calibrated")],block["reversed"]["hits"],
                  block["exchanged"]["total"],block["swap_gap"],len(block["calibrated"]["above"]))
    save("grade232.json",encoded(dict(inputs=src,unit=UNIT,refs=refs,results=results)),write)


if __name__=="__main__":
    run(mode())
