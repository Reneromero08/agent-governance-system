"""Search the whole passive two-height language for a surviving explanation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
from collections import Counter
from itertools import combinations
from grade276 import read, load, add, box, ETA, ctx, need, mode, save, encoded


def language(d,worlds):
    ids = [i for i,(_,a,b,j) in enumerate(d["taps"]) if a==3 and j>=0]
    valid = []
    errors = 0
    for i in ids:
        margin = min(abs(w[i]) for w in worlds)-ETA
        need(abs(margin)>2,"input boundary")
        if margin>0:
            valid.append(i)
    rows = []
    for i,j in combinations(ids,2):
        same = d["taps"][i][0]==d["taps"][j][0]
        if i in valid and j in valid:
            rows.append(("raw" if same else "cross",i,j))
        else:
            errors += 1
        if same:
            margin = min(abs(abs(w[i])-abs(w[j])) for w in worlds)-2*ETA
            need(abs(margin)>4,"interference boundary")
            if margin>0:
                rows.append(("mix",i,j))
            else:
                errors += 1
    return ids,rows,errors


def gauge(ids,bank):
    # Sign flips on two interfered inputs must agree for generic invariance.
    # Direct log magnitudes and pure controls add no sign equations.
    comp = {i:i for i in ids}
    for kind,i,j in bank:
        if kind=="mix":
            a,b = comp[i],comp[j]
            comp = {v:(a if w==b else w) for v,w in comp.items()}
    return sorted(Counter(comp.values()).values(),reverse=True)


def run():
    ctx.prec,ctx.threads = 192,1
    d = read("taps")
    singles = d["single"]
    worlds = singles+[add(x,y) for x,y in combinations(singles,2)]
    ids,rows,errors = language(d,worlds)
    ana = load("grade")["critical"]
    attempts = []
    for case in ana:
        if case["distance"]:
            continue
        a,b = case["pair"]
        s = case["single"]
        mixed = add(singles[a],singles[b])
        same = []
        cross = []
        for p in rows:
            x,y,_ = box(mixed,p,True)
            u,v,_ = box(singles[s],p,True)
            if p[0]=="cross":
                cross.append([x-v,y-u])
            else:
                same.append(max(x-v,u-y))
        lo,hi = max(x for x,_ in cross),min(y for _,y in cross)
        attempts.append(dict(pair=[a,b],single=s,same_misses=sum(z>0 for z in same),
                             worst_gap=max(same),shift=[lo,hi],
                             all_admit_overlap=max(same)<=0 and lo<=hi))
    need(any(c["all_admit_overlap"] for c in attempts),"passive wall absent")
    bank = load("design")["bank"]
    full,selected = gauge(ids,rows),gauge(ids,bank)
    need(all(d["taps"][i][0]==d["taps"][j][0] for k,i,j in rows if k=="mix"),
         "sign classes")
    print(len(rows),errors,full,len(selected),attempts)
    return dict(rows=dict(Counter(p[0] for p in rows)),unsafe=errors,attempts=attempts,
                sign_components=full,bank_sign_dimensions=len(selected))


if __name__=="__main__":
    create = mode()
    save("wall276.json",encoded(run()),create)
