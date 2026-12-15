"""Separate withheld books from decisions. Reuse the old exact grading definition.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter, defaultdict
from link45 import historical, halves, pick, FUTURE, PRIMARY, checked, paired, require
from trial45 import orders, LONG, COUNT, FRESH


def score(archive, old, choice):
    code,rule,*_ = historical()
    totals = defaultdict(Counter)
    rows = []
    facts = []
    require(len(archive)==COUNT,"lost bag")
    for i,bag in enumerate(archive):
        seed = FRESH+10*i
        future = halves(seed+2,FUTURE,code,rule)
        row = Counter()
        for name,sides in orders(seed):
            truth = sides[LONG:]
            jobs,book = pick(future,truth)
            memo, successes = {}, {}
            for k,(table,buys,work,writes) in bag[name]["terms"].items():
                require(buys<=(LONG if k.startswith("long") else 640),"budget")
                tag = str(table)
                if tag not in memo:
                    memo[tag] = checked(table,truth,jobs,book,code,rule)
                r = memo[tag]
                successes[k] = r["verified"]
                for scope in ([name,"primary"] if name in PRIMARY else [name]):
                    c = totals[scope+"/"+k]
                    c.update(r)
                    c.update(attempts=1,buys=buys,peak=0,bill=work+r["cost"],
                             writes=writes,false=r["complete"]-r["exact"])
                    c["peak"] = max(c["peak"],buys)
                    if k in bag[name]["queries"]:
                        q = bag[name]["queries"][k]
                        c.update(forks=int(bool(q["seed"] and q["seed"]["fork"])),
                                 rejected=q["receipt"]["conflict"], old_drafts=q["old_drafts"],
                                 fills=q["receipt"]["fills"])
            if name in PRIMARY:
                row.update(successes)
                require(successes["long45"]>=successes["long44"] and
                        successes["short45"]>=successes["short44"],"lost old table")
                facts.append([i,name,successes])
        rows.append(dict(row))
    summary = {}
    for k in rows[0]:
        c = totals["primary/"+k]
        fair,late = totals["fair/"+k],totals["late/"+k]
        summary[k] = dict(**c,sets=sum(row[k]>0 for row in rows),
                          noise=fair["writes"],noise_tables=fair["complete"],
                          late_false=late["false"],late_ok=late["verified"])
        print(k,{a:summary[k][a] for a in ("verified","sets","false","buys","bill",
                                         "noise","late_false","late_ok")},flush=True)
    intervals = {a+"/"+b:paired(rows,a,b) for a,b in
                 [(choice,"long44"),(choice,"short45"),(choice,"spread"),
                  (choice,"consecutive"),("short45","short44"),("long45","long44")]}
    old_tests = []
    for entry in old:
        i,name = entry["i"],entry["kind"]
        seed = 4483000+10*i
        sides = dict(orders(seed))[name][LONG:]
        job,book = pick(halves(seed+2,FUTURE,code,rule),sides)
        old_tests.append([i,name,checked(entry["terms"]["long45"][0],sides,job,book,code,rule)])
    c,ref = summary[choice],summary["long44"]
    target = (c["verified"]>=ref["verified"] and c["false"]==0 and
              c["peak"]<=640 and c["noise"]*10<=COUNT and c["bill"]<ref["bill"])
    print("16x",target,"paired",intervals,"diagnostics",old_tests,flush=True)
    return dict(choice=choice,target=target,summary=summary,totals=totals,
                rows=rows,comparisons=intervals,diagnostics=old_tests,streams=facts)
