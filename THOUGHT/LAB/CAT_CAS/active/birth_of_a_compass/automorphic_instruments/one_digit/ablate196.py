"""Hold the recovered parameter fixed while removing prime weights at the reconstruction step.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B ablate196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import numpy as np

from band196 import P,TARGETS,check,finish,options,pins,require
from choose188 import blind_map,loan
from exchange188 import align
from profiles import BoundedContour
from prime_observer import dirichlet_coefficients
from gas196 import POINTS,pairs,radial,stats,errors

AXES = (*P,*TARGETS)
LABELS = tuple(str(p) for p in AXES[7:])+("shift",)


def waves(job,contour):
    packet,full = job
    x,receipt = loan([q/1e6 for q in packet])
    w = full["fit"]["wide"]
    vals = np.r_[x,np.clip(w["raw"],-2.,2.)]
    n = np.arange(1,48)
    y = np.exp(np.arange(1025)*(15/4096))
    arg = 2*np.pi*np.outer(y,n)
    out = {}
    r = w["r"]
    table = contour.scaled_k(arg,r)
    for k,name in enumerate(LABELS,8):
        if name=="shift":
            k = 12
            r += .01
            table = contour.scaled_k(arg,r)
        c = dirichlet_coefficients(AXES[:k],vals[:k],limit=47)
        signal = y**1.5*(table@(n*c))
        signal[0] = 0.
        signal /= max(abs(signal))
        signal[[0,-1]] *= .5
        b = np.rint(signal*2**52).astype(np.int64).tolist()
        if name=="47":
            require(b==full["b"],"Full reconstruction changed")
        series = np.exp(-np.outer(POINTS,np.log(n)))@c
        out[name] = dict(wave=radial(b,r),series=pairs(series[1:]/series[0]))
    return dict(receipt=receipt,ratios=out)


def numbers(values):
    return [complex(float(a),float(b)) for a,b in values]


def run(args):
    src = pins("ablate196.py","ABLATE196.md","gas196.py","gas_score.json","catalogue.json",
               "predictions.json","gas_predictions.json","public.json","gas_direct.json","exchange188.py")
    packets = check("public.json")["packets"]
    jobs = list(zip(packets,check("predictions.json")["rows"]["shared"],strict=True))
    contour = BoundedContour.build(1.50,1216)
    outcomes = blind_map(lambda t:waves(t,contour),jobs,args)
    forms = align(check("catalogue.json")["forms"],packets)
    refs = {q["index"]:q["ratios"] for q in check("gas_direct.json")["forms"]}
    baseline = check("gas_predictions.json")["rows"]
    records = []
    for t,o,f in zip(outcomes,baseline,forms,strict=True):
        all_ratios = t["ratios"]
        require(all_ratios["47"]["wave"]==o["estimates"]["shared_wave"],"Full ratio changed")
        grid_errors = []
        for mesh in refs[f["index"]]:
            grid_errors.append({k:{s:errors(r,numbers(mesh)) for s,r in v.items()}
                                for k,v in all_ratios.items()})
        records.append(dict(index=f["index"],receipt=t["receipt"],meshes=grid_errors,
                            change=errors(all_ratios["37"]["wave"],numbers(all_ratios["47"]["wave"]))))
    summary = {}
    for k in LABELS:
        grids = []
        for mesh in (0,1):
            rows = [t["meshes"][mesh][k] for t in records]
            vals = {s:stats([e for t in rows for e in t[s]]) for s in ("wave","series")}
            grids.append(dict(**vals,pass_states=sum(max(t["wave"])<1e-5 for t in rows),
                              wins=sum(max(t["wave"])<max(t["series"]) for t in rows)))
        summary[k] = grids
    changes = stats([q for t in records for q in t["change"]])
    n = len(forms)
    tests = dict(kept=all(t["pass_states"]==n for t in summary["37"]),
                 beats=all(t["wins"]==n for t in summary["37"]),
                 shift=all(t["pass_states"]<n for t in summary["shift"]))
    print({k:(r[1]["pass_states"],r[1]["wave"]["maximum"]) for k,r in summary.items()})
    print(changes,tests)
    finish("ablation.json",src,args.write,summary=summary,rows=records,change=changes,tests=tests,
           scope="Known panel, same fit. Prefix varies only at reconstruction.")


if __name__=="__main__":
    run(options(__doc__))
