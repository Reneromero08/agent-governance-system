"""Independently invert all fixed-position forecasts in real ball arithmetic and recheck each target.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""


import json

from flint import arb,ctx

from drift231 import UNIT,CAP,points,matrix,error
from grade229 import audit
from panel231 import GRID,layout
from peel227 import HERE,digest,encoded,lock,mode,need,save

SRC = ("panel231.json","blind231.json","panel231.py","blind231.py","drift231.json",
       "drift231.py","grade229.py","angular229.py","budget229.py","peel227.py")


def rows(d):
    return dict(fresh=d["fresh"],primary=[x for x,y in d["pairs"]],
                conjugate=[y for x,y in d["pairs"]])


def recheck(key,block,ops,signs,signals,inputs,forecasts,truth,score):
    es = (0,) if block in ("clean","contrast") else (-1,1)
    conditions = [(pos,[arb(e*s*95)/10**7 for s in signs]) for pos in inputs for e in es]
    need(len(conditions)==score["n"],"Protocol")
    n = 0
    worst = [[-1] for _ in range(3)]
    drift = 0
    misses = []
    for i,(v,trial,target) in enumerate(zip(signals,forecasts,truth,strict=True)):
        need(len(target)==3 and len(trial)==len(conditions),"Trial shape")
        failed = [False]*3
        for j,((idx,delta),triple) in enumerate(zip(conditions,trial,strict=True)):
            calc = audit([v[k] for k in idx],delta,ops)
            for k,(val,guess,(lo,hi)) in enumerate(zip(calc,triple,target,strict=True)):
                need(lo<=hi,"Reversed reference")
                gap = int((abs(val*UNIT-guess)*1000).upper().ceil().unique_fmpz())
                drift = max(gap,drift)
                far = max(guess-lo,hi-guess)
                near = max(0,guess-hi,lo-guess)
                worst[k] = max(worst[k],[far,i,j])
                if near>CAP:
                    failed[k] = True
                else:
                    need(far<=CAP,"Ambiguous interval")
                n += 1
        misses.extend([i,k] for k in range(3) if failed[k])
    need(score["worst"]==worst and score["misses"]==misses and not score["unclear"],"Wrong score")
    need(score["hit"]==3*len(truth)-len(misses) and score["miss"]==len(misses) and
         score["open"]==0 and not score["above"],"Accounting")
    need(drift<10**5,"Implementation drift")
    return n,drift


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {f:digest(lock(f)) for f in SRC}
    for f in ("grade231.py","grade231.json","replay231.py"):
        src[f] = digest((HERE/f).read_bytes())
    panel,pred,grade,bud = [json.loads((HERE/(x+"231.json")).read_bytes())
                            for x in ("panel","blind","grade","drift")]
    need(pred["unit"]==grade["unit"]==UNIT and panel["ticks"]==10**14,"Units")
    sites,index = layout()
    need(index==panel["index"] and len(sites)==117,"Measurement order")
    signals = rows(panel)
    results = {}
    for key,(common,jitter) in GRID.items():
        ops = matrix(*points(key))
        L,_ = ops
        current = bud["tables"][key]
        signs = current["direction"]
        need(all(v*L[1,j]>0 for j,v in enumerate(signs)),"Sensitivity")
        count = peak = 0
        for label,values in signals.items():
            for block,ppb in (("clean",0),("common",common),("jitter",jitter),("contrast",1000000)):
                score = grade["results"][key][label][block]
                n,d = recheck(key,block,ops,signs,values,index[key][block],
                              pred["predictions"][key][label][block],grade["refs"][label],score)
                need(score["bounds"]==error(current,ppb,"independent" if block=="jitter" else "common"),
                     "Changed error bound")
                count += n
                peak = max(peak,d)
        results[key] = dict(total=count,peak=peak)
        print(key,count,peak,flush=True)
    need(sum(s["total"] for s in results.values())==23040,"Total forecasts")
    save("replay231.json",encoded(dict(inputs=src,scale=10**15,checks=results)),write)


if __name__=="__main__":
    run(mode())
