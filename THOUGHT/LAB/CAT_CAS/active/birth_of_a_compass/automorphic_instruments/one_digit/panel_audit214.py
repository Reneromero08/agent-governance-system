"""Reconcile every admission, forecast, count, mesh and search bill in the two panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
import json
from unittest.mock import patch

from band214 import CEILING, COUNT, JOURNAL, LOW, RULES, WIDTH, check, require
from direct208 import entry
from gas196 import POINTS, pairs
from mesh198 import discrepancy
from observe214 import extra
from score198 import align
from score200 import evaluate
from strict_match import signature_ok
import cost206
import forecast212
import geometry200
import score194
import score212

DATA = (*score194.DATA,"eleven","edges","search","extension","sparse","selection","weights","queue",
        "extra_matches","extra_fourths")
SRC = ("panel_audit214.py","direct208.py",JOURNAL.name,"score198.py","score200.py","mesh198.py",
       "observe214.py","weights214.py","score212.py","cost206.py","geometry200.py","queue214.py",
       "sparse214.py","select214.py","gas196.py","../hardening/strict_match.py",
       *(k for k in score194.SOURCES if not k.endswith(".json")),*(k+".json" for k in DATA))


def references(data):
    forms = data["catalogue"]["forms"]
    ordered = align(forms,data["eleven"]["packets"],11)
    waves = data["waves"]["forms"]
    direct = data["direct"]
    lookup = {v["index"]:v for v in direct["forms"]}
    lines = JOURNAL.read_bytes().splitlines(keepends=True)
    key = json.loads(lines[0])["run"]
    require(len(lines)==len(ordered)==len(lookup) and set(lines)=={
        entry(key,f,lookup[f["index"]]) for f in forms},"Journal mismatch")
    require(data["predictions"]["points"]==data["sparse"]["points"]==direct["points"]
            ==pairs(POINTS[1:]),"Gas sites")
    with patch.multiple(score194,LOW=LOW,CEILING=CEILING,RULES=RULES):
        second,health = score194.coverage(data["catalogue"],data["public"],direct,waves)
    first = {i:list(map(D,v["searches"][0]["zeros"])) for i,v in lookup.items()}
    gaps = []
    for row in waves:
        i = row["index"]
        if signature_ok(row["first_three"],3) and signature_ok(first[i],4):
            err = max(abs(D(str(x))-y) for x,y in zip(row["first_three"],first[i][:3],strict=True))
            gaps.append(float(err))
            if err>=D(".001"):
                health["faults"].append([i,"first triple"])
    health["first_wave"] = max(gaps,default=None)
    health["gas_mesh"] = max(discrepancy(v)[1] for v in lookup.values())
    for i,v in lookup.items():
        if discrepancy(v)[1]>1e-7:
            health["faults"].append([i,"gas mesh"])
    health["faults"].extend([i,"coefficient grid"] for i in data["weights"]["faults"])
    health["catalogue"] = bool(len(ordered)>=10 and data["survey"]["covered"] and not data["survey"]["flags"])
    return ordered,lookup,(first,second),health


def search_cost(data):
    args = data["search"],data["eleven"]["packets"],data["predictions"]["rows"]["fixed"]
    with patch.multiple(cost206,WIDTH=WIDTH,CEILING=CEILING,COUNT=COUNT), \
            patch.multiple(score212,check=check,WIDTH=WIDTH),patch.object(forecast212,"check",check):
        account = score212.cost(*args)
    bills = []
    with patch.object(geometry200,"WIDTH",WIDTH):
        for trial in data["queue"]["tries"]:
            for step in trial["steps"]:
                bills.append(geometry200.bill({20},{"20":step["fit"]["wide"]},[],1))
    return dict(initial=account["before"],including_edges=account["total"],supplement=geometry200.add(bills))


def panel(data,supplement):
    sparse = list(data["sparse"]["rows"])
    choices = list(data["selection"]["rows"])
    if supplement:
        data = dict(data,**{k:extra(k+".json") for k in ("predictions","matches","fourths")})
        i = data["queue"]["packet"]
        a = data["queue"]["addition"]
        if a:
            require(sparse[i]["abstained"] and choices[i] is None,"Overwrite")
            sparse[i],choices[i] = a["sparse"],a["selection"]
    dense = data["predictions"]["rows"]["fixed"]
    for j,(s,d,c) in enumerate(zip(sparse,dense,choices,strict=True)):
        require(j==s["packet"] and s["abstained"]==d["abstained"]==(c is None),"Availability")
        if c:
            receipt = s["receipt"]
            require(receipt["before"]==receipt["after"] and receipt["changed"]>0,"Loan")
    return data,sparse,choices,dense


def identities(data,ordered,lookup,refs):
    report = evaluate("fixed",data,ordered,lookup,refs)
    waves = data["waves"]["forms"]
    pairs_found = data["matches"]["matches"]["fixed"]["pairs"]
    assigned = {j:waves[h]["index"] for h,j in pairs_found}
    require(len(set(assigned.values()))==len(assigned)==len(pairs_found),"Reciprocity")
    for j,(row,f) in enumerate(zip(report["rows"],ordered,strict=True)):
        i = f["index"]
        require(i==row["index"],"Index")
        row["match"] = assigned.get(j)==i
        row["count_resolved"] = not row["abstained"] and i not in report["audit"]["unsettled"]
        row["nodes"] = bool(row["match"] and row["count_resolved"] and row["fourth"] and
                            all(e is not None and e<=.001 for e in row["fourth"]))
    return report
