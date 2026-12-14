"""Replay the frozen quartet forecasts and count exclusively nonlocal ties.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade243.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from blind_atoms242 import complete
from bound235 import load, pins
from forecast243 import STUDY, FROZEN, PLAN, FIRST, forecast, parts
from gas243 import observe, census, motion
from inspect240 import columns,validate
from peel227 import lock, encoded, digest, need, mode, save
from screen242 import near, source
from train243 import hide, LINKS, message


def verify_encoder(frozen):
    model = load(STUDY)["model"]
    index = dict(zip(complete(model["sources"]),model["classes"],strict=True))
    roles, = model["roles"]
    labels = {l:index[hide(l)] for l in LINKS}
    shapes = Counter()
    for a,b in combinations(LINKS,2):
        same = labels[a]==labels[b]
        need(same==(message(a)==message(b)),"Wrong message equality")
        if not same:
            continue
        edges = motion(a,b)
        shape = tuple(sorted(Counter(v for i,j in edges for v in (i,j)).values()))
        shapes[shape] += 1
        for task in ("possible","sent"):
            geometry = parts(hide(a),hide(b),set(roles),task=="sent")
            k = frozen["screens"][task]["templates"].index(geometry)
            need((len(edges),k) in ((3,0),(2,1)),"Type mismatch")
    total = len(labels)*(len(labels)-1)//2
    known = len(model["queries"])
    return labels,dict(pairs=total,new_comparisons=total-known,queries=known,
                       messages=len(set(labels.values())),equal=sum(shapes.values()),
                       degree_histogram=sorted(shapes.items()))


def separated(t,edges,x,blocks,home,width):
    if len(edges)!=2 or len({i//2 for i in t})<4:
        return None
    left,right = [[t[i] for i in e] for e in sorted(edges)]
    groups = [home[i//2] for i in left+right]
    if groups[0]!=groups[1] or groups[2]!=groups[3] or groups[0]==groups[2]:
        return None
    if min(len(blocks[g]) for g in groups)<2:
        return None
    gap = min(abs(abs(x[i])-abs(x[j])) for i in left for j in right)
    if gap<=width:
        return None
    return dict(gap=gap,pairs=[left,right],island_ids=[groups[0],groups[2]])


def summary(rows,eligible):
    sets = [t for t,value in rows.items() if value and eligible(t)]
    types = Counter(rows[t] for t in sets)
    mirrors = {tuple(sorted(i^1 for i in t)) for t in sets}
    return dict(total=len(sets),triple_only=types[1],two_pairs_only=types[2],
                both=types[3],reflected_groups=len({min(t,tuple(sorted(i^1 for i in t))) for t in sets}),
                unmatched_mirrors=len(mirrors-set(sets)))


def replay(frozen,x,routes,labels,stress):
    rows,refs = source("mixed")
    data = columns(rows,(7,),stress)
    slack = validate(data,refs)
    candidates,counts = census(len(rows),FIRST,near(data))
    need(sum(counts)==frozen["all"],"Incomplete quartet census")
    print("Gas",stress,len(candidates),"of",sum(counts),flush=True)
    blocks = frozen["old_islands"]
    home = {i:k for k,block in enumerate(blocks) for i in block}
    width = max(d for form in frozen["screens"]["possible"]["templates"] for _,d in form)
    flags = {"possible":{},"sent":{}}
    strong = {key:{} for key in flags}
    law_hash = sha256()
    checks = Counter()
    distinct = lambda t: len({i//2 for i in t})==4
    for t in candidates:
        support,collisions = observe(data,t,labels)
        checks[len(support)] += 1
        law_hash.update(bytes(t))
        law_hash.update(bytes(v for link in sorted(support) for v in link))
        law_hash.update(b"\xff")
        for a,b in collisions:
            edges = motion(a,b)
            bit = {2:2,3:1}[len(edges)]
            for task in flags:
                if task=="sent" and message(a)!=message((0,0)):
                    continue
                flags[task][t] = flags[task].get(t,0)|bit
                if task=="sent" and (0,0) not in (a,b):
                    continue
                info = separated(t,edges,x,blocks,home,width)
                if info and t not in strong[task]:
                    strong[task][t] = dict(quartet=t,links=[a,b],**info)

    scores = {}
    for task,hits in flags.items():
        mask = routes[task]
        errors = sorted(t for t,v in hits.items() if v&mask.get(t,0)!=v)
        # Give the local control every tight triple, even one made of old
        # levels. To count a miss, even the larger possible window must fail.
        missed = [t for t in hits if not routes["possible"].get(t,0)&1]
        strong_cases = {t:d for t,d in strong[task].items() if flags["possible"][t]==2}
        need(set(strong_cases)<=set(missed),
             "Separated witness has a tight triple")
        example = None
        if strong_cases:
            t = max(strong_cases,key=lambda t:strong_cases[t]["gap"])
            example = dict(strong_cases[t],wave_scaled=[x[i] for i in t])
        record = dict(all=summary(hits,lambda t:True),four_levels=summary(hits,distinct),
                      type_misses=len(errors),first_misses=errors[:2],local_misses=len(missed),
                      local_four=sum(map(distinct,missed)),
                      strong=summary({t:2 for t in strong_cases},lambda t:True),
                      example=example,hash=digest(encoded(sorted(hits.items()))),
                      strong_hash=digest(encoded(sorted(strong_cases))))
        scores[task] = record
        print(task,record["all"],"missed",len(errors),"triple misses",len(missed),
              "strong",record["strong"]["total"],"example",example,flush=True)
    return dict(sensors=slack,candidates=len(candidates),histogram=counts,
                support_sizes=sorted(checks.items()),support_hash=law_hash.hexdigest(),
                scores=scores),flags


def run(write):
    for f in (STUDY,FROZEN,PLAN,"reader243.py","forecast243.py","train243.py"):
        lock(f)
    frozen,x,routes = forecast()
    need(encoded(frozen)==lock(FROZEN),"Predictions changed")
    labels,encoder = verify_encoder(frozen)
    print(encoder,flush=True)
    a,left = replay(frozen,x,routes,labels,False)
    b,right = replay(frozen,x,routes,labels,True)
    diff = {task:len(set(left[task].items())^set(right[task].items())) for task in left}
    from replay_window import SRC
    from band_audit242 import REFERENCES
    files = (*SRC,STUDY,FROZEN,PLAN,"forecast243.py","train243.py","reader243.py",
             "grade243.py","gas243.py","inspect240.py","screen241.py","screen242.py",
             "forecast240.py","forecast241.py","band_audit242.py",
             *(name+".json" for name in REFERENCES))
    save("grade243.json",encoded(dict(inputs=pins(*files),encoder=encoder,nominal=a,
                                     stress=b,stress_difference=diff)),write)


if __name__=="__main__":
    run(mode())
