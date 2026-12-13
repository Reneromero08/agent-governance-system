"""Reconcile identities, search costs, controls and all three panels before judging the two policies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band216 import JOURNAL, SEALED, check, committed, finish, options, pins, require, routed
import bend216
import diagnose214
import geometry200
import grade214 as old
import observe216
import panel_audit214 as audit
import policy216
import queue216

PANELS = ("initial","primary","augmented")
DATA = (*audit.DATA[:-2],"primary_matches","primary_fourths","policy","fold",
        "jump","jump_matches","jump_fourths")
SRC = ("grade216.py","bend216.py","jump216.py","policy216.py","queue216.py","observe216.py",
       "diagnose214.py","disc214.py","budget214.py","fold214.py",JOURNAL.name,
       *(k for k in old.SRC if not k.endswith((".json",".jsonl"))),*(k+".json" for k in DATA))


def panel(data,tag):
    require(tag in PANELS,"Unknown method")
    s,c = data["sparse"]["rows"],data["selection"]["rows"]
    policy = list(data["policy"]["rows"])
    if tag=="initial":
        return data,s,c,[v if x else None for v,x in zip(policy,c,strict=True)]
    s,c = queue216.merge(data["queue"],s,c)
    label = "primary"
    if tag=="augmented":
        s,c = queue216.merge(data["jump"],s,c)
        for a in data["jump"]["additions"]:
            require(policy[a["packet"]]["abstained"],"Replaced policy")
            policy[a["packet"]] = a["policy"]
        label = "jump"
    bank = (observe216.primary if tag=="primary" else bend216.augmented)("predictions.json")
    current = dict(data,predictions=bank,matches=data[label+"_matches"],fourths=data[label+"_fourths"])
    return current,s,c,policy


def search_bill(data):
    q = data["queue"]
    require([r["packet"] for r in q["trials"]]==data["edges"]["remaining"],"Queue coverage")
    for r in q["trials"]:
        queue216.verify(r,data["search"]["logs"][r["packet"]])
    tries = [t for r in q["trials"] for t in r["tries"]]
    with routed(audit):
        bill = audit.search_cost(dict(data,queue=dict(tries=tries)))
    require(bill["supplement"]["fits"]==sum(len(t["steps"]) for t in tries),"Uncharged step")
    bill["queue_candidates"] = len(tries)
    bill["primary"] = geometry200.add([bill["including_edges"],bill["supplement"]])
    bill["jump"] = data["jump"]["cost"]
    bill["augmented"] = geometry200.add([bill["primary"]]+([bill["jump"]] if bill["jump"] else []))
    return bill


def reconcile(data,tag,ordered,lookup,refs,health):
    d,sparse,choices,policies = panel(data,tag)
    roots = audit.identities(d,ordered,lookup,refs)
    bad = {v[0] for v in health["faults"]}
    dense = d["predictions"]["rows"]["fixed"]
    charges = data["policy"]["table"]
    folded = {v["packet"]:v for v in data["fold"]["rows"]}
    rows,diagnostics = [],[]
    for i,(s,c,t,r,w,pol) in enumerate(zip(sparse,choices,dense,roots["rows"],data["weights"]["rows"],
                                             policies,strict=True)):
        require(s["abstained"]==t["abstained"]==(c is None) and i==s["packet"],"Availability")
        targets = lookup[r["index"]]["ratios"]
        row = old.measure(i,s,c,t,r,w,targets,bad)
        rows.append(row)
        if s["abstained"]:
            require(pol is None or pol==dict(packet=i,abstained=True),"Policy on abstention")
            diagnostics.append(dict(packet=i,abstained=True))
            continue
        for receipt in (s["receipt"],t["fit"]["receipt"]):
            require(receipt["before"]==receipt["after"] and receipt["changed"]>0,"Restoration")
        require(policy216.forecast((s,c,charges))==pol,"Policy drift")
        if tag=="primary":
            diagnostics.append(diagnose214.measure(dict(budget=dict(charges=charges)),s,pol["budget"],
                                                   pol["disks"],folded[i],row,targets))
    doc = dict(rows=rows,roots=roots,summary=old.summarize(rows))
    if tag=="primary":
        require(sorted(folded)==[r["packet"] for r in rows if not r["abstained"]],"Missing fold")
        doc["diagnostic"] = dict(rows=diagnostics,summary=diagnose214.summary(diagnostics))
    return doc


def extra_trials(data,ordered,report):
    rows = []
    for t in data["jump"]["trials"]:
        i = t["packet"]
        f = ordered[i]
        r = report["augmented"]["rows"][i]
        require(report["primary"]["rows"][i]["abstained"] and r["abstained"]!=t["accepted"],
                "Changed availability on follow-up")
        p = t["proposal"]
        err = [abs(Q(p["center"])-Q(f[k])) for k in ("r","second_r")] if p else []
        ok = bool(err and max(err)<=Q(1,100) and r["nodes"] and r["dense"] and
                  not (r["reference_fault"] or r["faults"] or any(j<=157 for j in r["missed"])))
        rows.append(dict(packet=i,index=f["index"],center=p and p["center"],errors=list(map(float,err)),
                         accepted=t["accepted"],success=ok))
    lost = [x["packet"] for x,y in zip(report["primary"]["rows"],report["augmented"]["rows"],strict=True)
            if x["match"] and not y["match"]]
    require([t["packet"] for t in rows]==data["queue"]["unresolved"],"Incomplete follow-up")
    return dict(rows=rows,lost=lost,success=all(t["success"] for t in rows) and not lost)


def run(write):
    committed(*SEALED,"matches","fourths","primary_matches","primary_fourths","jump","jump_matches",
              "jump_fourths")
    src = pins(*SRC)
    data = {k:check(k+".json") for k in DATA}
    with routed(audit):
        ordered,lookup,refs,health = audit.references(data)
    cost = search_bill(data)
    report = {}
    for tag in PANELS:
        report[tag] = reconcile(data,tag,ordered,lookup,refs,health)
        stats = report[tag]["summary"]
        print(tag,stats["nodes"],stats["joint"],stats["arms"]["primary"]["guided"],stats["oracle"],flush=True)
    jump = extra_trials(data,ordered,report)
    print("Follow-up",jump)
    print("Reference checks",health)
    finish("results.json",src,write,health=health,cost=cost,report=report,jump=jump,
           scope="All admissions. Primary includes the queue. Augmented adds a diagnostic. "
                 "Summary.joint is the legacy through-157 wave test. See judge216 for the chosen output.")


if __name__=="__main__":
    run(options(__doc__).write)
