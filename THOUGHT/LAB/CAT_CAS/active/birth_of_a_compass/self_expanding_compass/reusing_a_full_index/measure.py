"""Account for every case, both pooled and paired. Report repeated topologies separately.

FRAME: readout
OFF-FRAME: scalar verification of frozen search and storage certificates
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from collections import Counter
from random import Random
from statistics import mean

from cursors import check
from streams import GENERATED


def comparison(rows,s=4096):
    arms = [r["trials"][str(s)]["arms"] for r,t in rows]
    ref = [t["initial"] for r,t in rows]
    out = dict(n=len(rows),initial=sum(ref),optimum=sum(t["minimum"] for _,t in rows))
    for choice in arms[0]:
        results = [a[choice] for a in arms]
        counts = [r["mask"] is not None for r in results]
        passes = [max([p for _,p,_ in r.get("log",[])]+[0]) for r in results]
        paid = sum(r["mask"].bit_count() if r["mask"] else k for k,r in zip(ref,results,strict=True))
        out[choice] = dict(done=sum(counts),paid=paid,visits=sum(r["visits"] for r in results),
                peak=max(r["peak"] for r in results),changed=sum(r["plan"] is not None for r in results),
                repeat=sum(p>1 for p in passes),solved_repeat=sum(
                    p>1 and ok for p,ok in zip(passes,counts,strict=True)))
        if choice!="learned":
            delta = [int(a["learned"]["mask"] is not None)-ok for a,ok in zip(arms,counts,strict=True)]
            out["vs_"+choice] = dict(gain=mean(delta),wins=delta.count(1),losses=delta.count(-1),
                    different=sum(a["learned"]!=a[choice] for a in arms),
                    wins_with_repeats=sum(d>0 and any(z[1]>1 for z in a["learned"].get("log",[]))
                                          for a,d in zip(arms,delta,strict=True)))
    return out


def interval(rows,choice):
    arms = [r["trials"]["4096"]["arms"] for r,t in rows]
    d = [int(a["learned"]["mask"] is not None)-int(a[choice]["mask"] is not None) for a in arms]
    rng = Random(3710027)
    resampled = sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(10000))
    return [resampled[249],resampled[9749]]


def scores(groups):
    pool = groups[0]+groups[1]
    new = [[(r,t) for r,t in g if t["group"] in GENERATED] for g in groups]
    fresh = new[0]+new[1]
    check(list(map(len,new))==[72,72] and len({r["source"] for r,t in pool})==216,
          "Duplicate or missing case")
    by = {g:comparison([(r,t) for r,t in pool if t["group"]==g]) for g in sorted({
        t["group"] for _,t in pool})}
    curves = {str(s):comparison(fresh,s) for s in (512,2048,4096,65536)}
    all_ = comparison(pool)
    cohorts = list(map(comparison,new))
    useful = (curves["4096"]["vs_parent"]["gain"]>=.05 and not all_["vs_parent"]["losses"]
              and all(g["vs_parent"]["gain"]>0 for g in cohorts))
    missed = [(r,t) for r,t in fresh if r["trials"]["4096"]["arms"]["learned"]["mask"] is None]
    extra = {label:sum(r["trials"]["65536"]["arms"][label]["mask"] is not None for r,t in missed)
             for label in ("parent","learned")}
    return dict(all=all_,by=by,cohorts=cohorts,curves=curves,useful=useful,
                missing=dict(Counter(str(t["minimum"]) for r,t in missed)),expanded=extra,
                intervals={a:interval(fresh,a) for a in ("parent","fixed","once")})
