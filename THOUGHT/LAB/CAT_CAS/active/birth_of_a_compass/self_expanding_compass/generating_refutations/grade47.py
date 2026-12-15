"""Grade the same withheld jobs across buyers, including the cases they refuse.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict

from links47 import historical,halves,pick,checked,require,paired,PRIMARY,START,LONG


def mark(entry,sides,future,code,rule):
    truth = sides[LONG:]
    jobs,book = pick(future,truth)
    cache = {}
    out = {}
    for name,(tbl,n,fee,installed) in entry["rows"].items():
        require(417<=n<=640 and installed==int(bool(tbl)),"budget or installation mismatch")
        key = str(tbl)
        if key not in cache:
            cache[key] = checked(tbl,truth,jobs,book,code,rule)
        grade = cache[key]
        info = entry["notes"].get(name,{})
        out[name] = dict(**grade,wrong=grade["complete"]-grade["exact"],paid=n,
                         bill=fee+grade["cost"],issued=installed,skips=1-installed,
                         early=info.get("early",0),multiple=int(info.get("initial",0)>1),
                         initial=info.get("initial",0),live=info.get("live",0),
                         split=info.get("split",0),settled=info.get("settled",0),
                         probes=info.get("work",{}).get("probe",0))
    return out


def evaluate(archive,diagnostic,schedules,start,count):
    require(len(archive)==count,"bag loss")
    code,rule,*_ = historical()
    seed = START+10
    exposed = mark(diagnostic,dict(schedules(seed))["alias"],halves(seed+2,128,code,rule),code,rule)
    totals = defaultdict(Counter)
    by_bag = defaultdict(list)
    changes = []
    for i,bag in enumerate(archive):
        seed = start+10*i
        future = halves(seed+2,128,code,rule)
        primary = Counter()
        for kind,sides in schedules(seed):
            grades = mark(bag[kind],sides,future,code,rule)
            for key,r in grades.items():
                for scope in ([kind,"primary"] if kind in PRIMARY else [kind]):
                    c = totals[scope+"/"+key]
                    c.update(r)
                    c["peak"] = max(c["peak"],r["paid"])
                    c["count"] += 1
                if kind in PRIMARY:
                    primary[key] += r["verified"]
            if kind not in PRIMARY:
                by_bag[kind].append({k:r["verified"] for k,r in grades.items()})
            if kind in (*PRIMARY,"alias","triple","change"):
                active = grades["active"]
                if not active["verified"] or not grades["parent"]["verified"]:
                    changes.append([i,kind,{k:[v["verified"],v["wrong"]] for k,v in grades.items()}])
        by_bag["primary"].append(dict(primary))
    comp = {}
    for group,rows in by_bag.items():
        require(len(rows)==count,"scope")
        comp[group] = {k:paired(rows,"active",k) for k in rows[0] if k!="active"}
        print(group,"verified, wrong, paid, bill",flush=True)
        for k in ("parent","veto","double","strict","single","rotate","random","spread","active"):
            c = totals[group+"/"+k]
            print(k,c["verified"],c["wrong"],c["paid"],c["bill"])
    checks = dict(
        retain=totals["primary/active"]["verified"]>=totals["primary/parent"]["verified"]
               and totals["primary/active"]["wrong"]==0,
        alias=comp["alias"]["parent"]["lo"]>0 and
              totals["alias/active"]["wrong"]<totals["alias/parent"]["wrong"],
        triple=comp["triple"]["double"]["lo"]>0,
        selective=all(comp[g]["random"]["lo"]>0 for g in ("alias","triple")),
        shifted=totals["change/active"]["verified"]>=totals["change/parent"]["verified"]
                and totals["change/active"]["wrong"]<=totals["change/parent"]["wrong"],
        stress=all(totals[g+"/active"]["issued"]*10<=count for g in ("fair","outside","late")))
    print("checks",checks,"exposed",exposed["parent"]["wrong"],exposed["active"]["verified"])
    return dict(totals=totals,paired=comp,by_bag=by_bag,checks=checks,changes=changes,exposed=exposed)
