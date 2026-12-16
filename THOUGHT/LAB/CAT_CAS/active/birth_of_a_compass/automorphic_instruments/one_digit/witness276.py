"""Build a common transcript at the first calibration drift, with two fault stories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
from grade276 import (T,E,read,load,box,add,check_wiring,ctx,need,mode,save,encoded)


def boxes(bank,row,pilots,g,drift):
    out = []
    for p in bank:
        a,b,_ = box(row,p,True)
        k = g if p[0]=="cross" else 0
        out.append((a+k,b+k))
    out.extend([(g+drift-E,g+drift+E)]*len(pilots))
    return out


def witness(a,b):
    # All readings lie in both attainable intervals, except one per
    # explanation. Output raw log differences (z,-z) after port exchange.
    # On a fault the stable bias can fit the forward difference exactly.
    verdict = []
    faults = [[],[]]
    for j,((l,r),(x,y)) in enumerate(zip(a,b,strict=True)):
        lo,hi = max(l,x),min(r,y)
        if lo<=hi:
            z = (lo+hi)//2
        elif not faults[0]:
            z = (x+y)//2
            faults[0].append(j)
        else:
            z = (l+r)//2
            faults[1].append(j)
        verdict.append(z)
    for d,values in enumerate((a,b)):
        need([j for j,(z,(l,r)) in enumerate(zip(verdict,values)) if not l<=z<=r]==faults[d]
             and len(faults[d])<=1,"no common transcript")
    return dict(corrected=verdict,faults=faults)


def run():
    ctx.prec,ctx.threads = 192,1
    d = read("taps")
    bank,ctrl = check_wiring(d,load("design"))
    grade = load("grade")
    samples = d["single"]
    counts = [0]*(1+len(ctrl))
    for z in grade["critical"]:
        a,b = z["pair"]
        mixed = add(samples[a],samples[b])
        p = samples[z["single"]]
        gain = z["attainable_shift"]
        for c in range(len(ctrl)+1):
            if z["distance"]+c>2:
                continue
            witness(boxes(bank,mixed,ctrl[:c],0,0),boxes(bank,p,ctrl[:c],gain,0))
            counts[c] += 1
    need(counts==[s["weak"] for s in grade["stages"]],"rival count")
    worst = min(grade["critical"],key=lambda v:abs(v["near_inner"]))
    g = worst["near_inner"]
    a,b = worst["pair"]
    s = worst["single"]
    drift = (abs(g)-2*E+1)//2
    if g<0:
        drift = -drift
    m = boxes(bank,add(samples[a],samples[b]),ctrl,0,drift)
    p = boxes(bank,samples[s],ctrl,g,-drift)
    row = witness(m,p)
    need(len(row["faults"][0])==len(row["faults"][1])==1,"boundary")
    print(counts,[a,b,s],g,drift,row["faults"])
    return dict(counts=counts,pair=[a,b],single=s,log_ticks=T,per_trial_drift=abs(drift),
                science_shift=g,control_shift=g-2*drift,mixed=m,single_ranges=p,**row)


if __name__=="__main__":
    create = mode()
    save("witness276.json",encoded(run()),create)
