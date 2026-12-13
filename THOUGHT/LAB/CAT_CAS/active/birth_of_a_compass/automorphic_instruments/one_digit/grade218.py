"""Grade the two independent continuations against the same numerical comparisons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from unittest.mock import patch

from band218 import JOURNAL, SEALED, check, committed, finish, options, pins, require, routed
from observe218 import expanded, key
from strategy218 import PANELS, costs, policies
import grade216
import panel_audit214 as audit

DATA = (*audit.DATA[:-2],"policy","strategy","fold",
        *(key(tag,n) for tag in PANELS[1:] for n in ("matches","fourths")))
SRC = ("grade218.py","strategy218.py","observe218.py","rules218.py",JOURNAL.name,
       *(k for k in grade216.SRC if not k.endswith((".json",".jsonl"))),*(k+".json" for k in DATA))


def panel(data,tag):
    dense,sparse,choices = expanded(data,tag)
    arms = data["strategy"]["arms"]
    selected = policies(data,arms,tag)
    d = dict(data,predictions=dense,matches=data[key(tag,"matches")],fourths=data[key(tag,"fourths")])
    return d,sparse,choices,selected


def assignment(data,tag):
    bank = data[key(tag,"matches")]["matches"]["fixed"]["pairs"]
    return {j:data["waves"]["forms"][i]["index"] for i,j in bank}


def locations(data,ordered,report,tag):
    records = data["strategy"]["arms"][tag]["trials"]
    require([t["packet"] for t in records]==data["queue"]["unresolved"],"Omitted abstention")
    out = []
    for t in records:
        i,p = t["packet"],t["proposal"]
        roots = report[tag]["roots"]["rows"][i]
        require(report["queue"]["rows"][i]["abstained"] and t["accepted"]!=roots["abstained"],
                "Swapped abstention")
        refs = [Q(ordered[i][k]) for k in ("r","second_r")]
        row = dict(packet=i,index=ordered[i]["index"],paths=len(t["exhausted"]),
                   eligible=len(t["eligible_paths"]),called=bool(p),accepted=t["accepted"],
                   match=roots["match"],nodes=roots["nodes"],fourth=roots["fourth"])
        if p:
            require(len(t["steps"])==1,"Expected one local call")
            step = t["steps"][0]
            offsets = [(x-Q(p["end"]))/Q(p["dx"]) for x in refs]
            budget = [str(abs((x-Q(p["step"]))/(4*(x+1)))) if x>=0 else None for x in offsets]
            cover = [Q(p["low"])<=x<=Q(p["high"]) for x in refs]
            require(cover==[e is not None and Q(e)<=Q(1,40) for e in budget],"Interval drift")
            error = max(abs(x-Q(step["fit"]["wide"]["r"])) for x in refs)
            row.update(alarms=step["alarms"],offsets=list(map(str,offsets)),covered=cover,
                       minimum_discrepancy=budget,center_error=max(float(abs(x-Q(p["center"]))) for x in refs),
                       fit_error=str(error),accurate=error<Q(1,1000))
        else:
            require(not t["steps"] and not t["accepted"],"Uncharged rescue")
        out.append(row)
    before,after = (assignment(data,k) for k in ("queue",tag))
    changes = [[j,before.get(j),after.get(j)] for j in range(len(ordered)) if before.get(j)!=after.get(j)]
    calls = [v for v in out if v["called"]]
    return dict(rows=out,changes=changes,eligible_paths=sum(v["eligible"] for v in out),
                eligible_packets=sum(v["eligible"]>0 for v in out),called=len(calls),
                accepted=sum(v["accepted"] for v in out),tested=bool(calls),
                missed=[v["packet"] for v in calls if not all(v["covered"])],
                wrong=[v["packet"] for v in calls if v["accepted"] and not v["accurate"]],
                lost=[j for j in before if before[j]==ordered[j]["index"] and before[j]!=after.get(j)])


def run(write):
    committed(*SEALED,"waves",*(key(t,n) for t in PANELS for n in ("matches","fourths")))
    src = pins(*SRC)
    data = {k:check(k+".json") for k in DATA}
    with routed(audit):
        ordered,lookup,refs,health = audit.references(data)
    survey = data["survey"]
    health["scalar_missing"] = survey["overlap"]["left_unpaired"]
    health["matrix_missing"] = survey["overlap"]["right_unpaired"]
    health["equal_sets"] = health["catalogue"] and not health["scalar_missing"]
    require(costs(data,data["strategy"]["arms"])==data["strategy"]["cost"],"Search cost changed")
    report = {}
    for tag in PANELS if write else reversed(PANELS):
        # Only the predeclared midpoint arm receives a finer harmonic diagnostic.
        with patch.object(grade216,"panel",lambda d,_:panel(d,tag)):
            value = grade216.reconcile(data,"primary" if tag=="midpoint" else tag,ordered,lookup,refs,health)
        report[tag] = value
        summary = value["summary"]
        print(tag,summary["nodes"],summary["joint"],summary["through157"],summary["oracle"],flush=True)
    windows = {a:locations(data,ordered,report,a) for a in PANELS[2:]}
    print("Coverage",health["catalogue"],health["equal_sets"],health["faults"])
    for a,v in windows.items():
        print(a,v["called"],"accepted",v["accepted"],"interval misses",v["missed"],"wrong",v["wrong"])
    finish("results.json",src,write,health=health,report=report,windows=windows,
           scope="Both outcomes use all admissions. Midpoint is primary. The inherited joint field "
                 "grades wave and weights through 157. Older panel-specific tests, including the "
                 "192-height cap, are controls. Registered product scores are in judgment.")


if __name__=="__main__":
    run(options(__doc__).write)
