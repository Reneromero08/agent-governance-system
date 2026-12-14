"""Reconcile Band 4 labels, delayed answers and the two probe-7 questions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh check_transfer242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 audit which gas decisions the wave can predict before a new arrival
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import combinations
from math import sqrt
from statistics import mean, stdev

from adversary241 import check
from band_audit242 import REFERENCES, archive
from bound235 import load, pins
from check_gap242 import read_rows, check_lower
from forecast241 import lifts, parity
from mera242 import C, H, T, L, ERR, FIRST, ctx, forecasts, verify_witness
from partial242 import Archive
from peel227 import need, mode, save, encoded

TRAIN, TEST = range(FIRST), range(FIRST,76)
PEER = "../../neon_compass_aids/knowability_bridge/primon_cross_band_skip_audit"
OUT = "transfer_audit242.json"


def auc(v,labels):
    pos = [v[i] for i in TEST if i in labels]
    neg = [v[i] for i in TEST if i not in labels]
    need(pos and neg,"Empty class")
    return round(mean((x>y)+0.5*(x==y) for x in pos for y in neg),4)


def scores(seeds,x):
    # Signed triples are grouped by the level of their last arriving row.
    # No old risk can depend on a later observation in the online ranking.
    batch,online = [None]*76,[None]*76
    small,local,wide = set(),set(),set()
    hidden = {j for j,s in enumerate(seeds) if 43<=float(s)<44}
    minimum = None
    total = touched = 0
    v = []
    for k,z in enumerate(x):
        for value in (z,-z):
            j = len(v)
            v.append(value)
            if j<32:
                continue
            for a,b in combinations(range(j),2):
                d = max(v[a],v[b],value)-min(v[a],v[b],value)
                total += 1
                t = a,b,j
                if k in hidden or a//2 in hidden or b//2 in hidden:
                    touched += 1
                    if minimum is None or d<minimum[0]:
                        minimum = d,t
                if k<FIRST:
                    continue
                if online[k] is None or d<online[k]:
                    online[k] = d
                for i in (a//2,b//2,k):
                    if batch[i] is None or d<batch[i]:
                        batch[i] = d
                if d*C<=L:
                    small.add(t)
                if d*C<=2*(L+C*ERR):
                    local.add(t)
                if d*C<=2*(L+C*(ERR+H)):
                    wide.add(t)
    need(total==568840 and len(hidden)==4 and touched==86456,"Census")
    margin = minimum[0]*C-2*(L+C*ERR)
    need(margin>0,"No exclusion for [43,44)")
    gap = dict(all_triples=total,touching=touched,minimum_ticks=minimum[0],
               closest=minimum[1],margin_numerator=margin,denominator=C*T)
    return batch,online,small,local,wide,gap


def features(seeds):
    m = load("modes242.json")["rows"]
    s = load("sample242.json")["rows"]
    for rows in (m,s):
        need([v["seed"] for v in rows]==seeds,"Feature order")
    return [[float(v["share"][0]) for v in m],
            [mean(map(float,v["share"])) for v in m],
            [float(v["relative"][0]) for v in m],
            [sqrt(mean(z*z for row in v["values"]["amp"] for z in row)) for v in s]]


def centroid(columns,pos):
    need(set(pos)<set(TRAIN),"Training inputs")
    out = [0.0]*76
    for raw in columns:
        mu,sd = mean(raw[:FIRST]),stdev(raw[:FIRST]) or 1
        v = [(x-mu)/sd for x in raw]
        w = mean(v[i] for i in TRAIN if i in pos)-mean(v[i] for i in TRAIN if i not in pos)
        out = [x+w*y for x,y in zip(out,v)]
    return out


def members(ts):
    return {j//2 for t in ts for j in t}


def last(ts):
    return {max(t)//2 for t in ts}


def labels(columns,alarms,ties,batch,online):
    # The peer control intentionally reproduces the leakage for comparison.
    def split(ts):
        past = {t for t in ts if max(t)<2*FIRST}
        return members(past),members(ts)&set(TRAIN),ts-past
    old,mixed,w = split(alarms)
    prior,all_prior,r = split(ties)
    control = centroid(columns,mixed)
    fixed = centroid(columns,old)
    result = {}
    for key,tr,leak,events in (("warnings",old,mixed,w),("actual",prior,all_prior,r)):
        target = members(events)&set(TEST)
        result[key] = dict(early=sorted(tr),future_only=sorted(leak-tr),
                           participating=sorted(target),latest=sorted(last(events)),
                           pooled_centroid=auc(control,target),past_centroid=auc(fixed,target),
                           batch=auc([-z for z in batch],target),
                           online=auc([-z if z is not None else 0 for z in online],last(events)))
    peer = load(PEER+"_results.json")["part2_cross_band_physics_transfer"]
    model = peer["physics_only_4feat_centroid_no_r"]
    for key,col in (("warnings","nominal"),("actual","actual")):
        need(result[key]["pooled_centroid"]==model["cold_band4_auroc_"+col],"Peer mismatch")
    return result,w,r


def counterexamples(signed,local,wide,refs):
    forms = lifts(refs)
    count = on_band = 0
    for row in signed:
        t = tuple(row["triple"])
        need(t in wide-local,"Changed witness")
        witness = check([forms[i] for i in t],row["missing"],row["reports"])
        need(all(witness[k]==row[k] for k in witness),"Witness mismatch")
        verify_witness(witness)
        need(all(parity(p)!=parity(0) for p in witness["perms"]),"Wrong message")
        count += 1
        on_band += any(43<=float(refs[i//2]["seed"])<44 for i in t)
    need(count==28 and on_band,"Missing negative control")
    return dict(opposite_parity=count,touching=on_band)

def run(write):
    ctx.threads = 1
    seeds,x,_,narrow,guard = forecasts()
    need(FIRST==43 and 44<float(seeds[42])<45<=float(seeds[43]),"Wrong split")
    batch,online,point,local,wide,gap = scores(seeds,x)
    need(local==narrow and wide==guard,"Interval sweep mismatch")
    columns = features(seeds)

    # Only the audit below accesses the labels and reference boxes.
    alarms,ties = archive()
    report,w,r = labels(columns,alarms,ties,batch,online)
    need(r<=local and w<=wide and len(r)==14 and len(w)==30,"Archive")
    need(last(point)==last(r) and point<r,"Lost the distinction between tasks")
    refs = [row for name in REFERENCES for row in load(name+".json")["rows"]]
    need([v["seed"] for v in refs]==seeds,"Reference order")
    error = max(abs(z-u) for z,v in zip(x,refs) for u in v["gaps"][0])
    need(error<=ERR,"Wave allowance failed")
    negative = counterexamples(load("mera242.json")["audit"]["counterexamples"],local,wide,refs)

    ba = load("band_audit242.json")
    need(alarms==set(map(tuple,ba["nominal"])) and ties==set(map(tuple,ba["actual"])),"Labels")
    late = [t for t in sorted(ties) if any(40<=float(seeds[i//2])<41 for i in t)]
    need(late and all(float(seeds[t[-1]//2])>=45 for t in late),"Missing late ties")
    with Archive() as a:
        bounds = check_lower(read_rows(a),load("gap_witness242.json"))
    need([bounds[k]["lower_bound"] for k in ("extra","final")]==[109,94],"Prefix costs")
    mem = load("memory242.json")
    mask = sum(i>=FIRST for i in mem["mask"])
    touch = sum(max(p)>=FIRST for p in mem["blocked"])
    inside = sum(min(p)>=FIRST for p in mem["blocked"])
    need((mask,touch,inside)==(19,9,4),"ID binding")
    files = ("check_transfer242.py","sample242.json","modes242.json","mera242.py",
             "mera242.json","band_audit242.json","band_audit242.py","window242.json",
             "screen241.json","screen242.json","bound235.json","bound236.json",
             "memory242.json","gap_witness242.json","check_gap242.py","adversary241.py",
             PEER+".py",PEER+"_results.json",*(v+".json" for v in REFERENCES))
    out = dict(inputs=pins(*files),training=report,band4_mask=mask,touch=touch,inside=inside,
               historical=bounds,late=late,band43=gap,controls=negative,reference_error=error,
               point=sorted(point),missed=sorted(r-point),actual_screen=len(local),
               all_messages_screen=len(wide),unit=T,edge_numerator=L,edge_denominator=C*T)
    save(OUT,encoded(out),write)
    print(report)
    print("Actual message",len(point),"of",len(r),"misses",sorted(r-point))
    print("Band 43",gap,"counterexamples",negative)


if __name__=="__main__":
    run(mode())
