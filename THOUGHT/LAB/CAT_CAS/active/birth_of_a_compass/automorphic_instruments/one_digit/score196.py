"""Grade the registered estimates, joint uncertainty and both replies after sealing the matches.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band196 import LOW,CEILING,WIDTH,COUNT,ARMS,TARGETS,check,finish,options,pins,require
from questions196 import SOURCE
from exchange188 import align
from counts192 import audit
from audit192 import wave_score
from loss188 import dec,describe,compare
from grade188 import old
from assess196 import score
from forecast194 import messages
import score194


def grade(rows,forms,side):
    targets = [dict(index=f["index"],values=[dec(f[side][p-1]) for p in TARGETS]) for f in forms]
    raw = [t["fit"]["wide"]["raw"] for t in rows]
    weights = old.fields(targets,raw,("x41","x43","x47"))
    gaps = [dec(x[2])-f["values"][2] for x,f in zip(raw,targets,strict=True)]
    misses = [t["index"] for t,gap in zip(targets,gaps,strict=True) if abs(gap)>dec(".003")]
    sign,binning = [],[]
    for p,t,x in zip(rows,forms,raw,strict=True):
        require(p["message"]==messages(x[0]) and p["signs"]==[v>=0 for v in x[:2]],"Forecast drift")
        if p["signs"]!=[t[side][q-1]>=0 for q in (41,43)]:
            sign.append(t["index"])
        if p["message"]["predicted"]!=score194.direct_bin(t[side][40]):
            binning.append(t["index"])
    return dict(weights=weights,loss47=describe(gaps),failed_tight=sorted(misses),
                wrong_signs=sorted(sign),wrong_bin=sorted(binning)),targets,gaps


def costs(rows):
    unit = 9*(16*WIDTH+1)
    first = COUNT*9*(609+16*WIDTH+1)//2
    costs = [r["cost"] for r in rows]
    for c in costs:
        require(c["calls"]>COUNT and c["initial"]==first and c["minimum_norm"]>0,"Bad grid cost")
        require(c["full_width"]==c["calls"]*unit and first<c["total"]<=c["full_width"],"Bad trial cost")
    totals = {k:sum(c[k] for c in costs) for k in ("initial","calls","total","full_width")}
    return dict(**totals,savings=1-totals["total"]/totals["full_width"])


def run(write):
    sources = (*SOURCE,*score194.SOURCES,"assess196.py","score196.py","score194.py","reference196.py",
               "questions.json","verification.json",*(k+".json" for k in score194.DATA))
    frozen = pins(*sources)
    survey,cat,public,g,waves,matches,fourths,direct = [check(k+".json") for k in score194.DATA]
    questions = check("questions.json")["rows"]
    proof = check("verification.json")
    forms = align(cat["forms"],public["packets"])
    n = len(forms)
    require(proof["counts"]["bounds"]==6*n,"Unverified interval")
    bank = waves["forms"]
    with patch.multiple(score194,LOW=LOW,CEILING=CEILING):
        refs,health = score194.coverage(cat,public,direct,bank)
    arms,gaps,tests = {},{},dict(catalogue=n>=10 and survey["covered"],reference=not health["faults"])
    for k in ARMS:
        rows = g["rows"][k]
        zeros = fourths["rows"][k]
        require(len(rows)==len(zeros)==n,"Missing case")
        first,_,_ = grade(rows,forms,"first")
        second,targets,gaps[k] = grade(rows,forms,"second")
        checked = audit(rows,zeros)
        nodes = None
        if len(refs)==n and all(score194.signature_ok(t["first_three"],3) for t in bank):
            nodes = wave_score(k,rows,[t["roots"] for t in zeros],matches["matches"][k],bank,
                               targets,refs,second["weights"]["missed"])
        tests[k] = bool(nodes and nodes["end_to_end"]==n)
        arms[k] = dict(first=first,second=second,nodes=nodes,count=checked)
        print(k,second["loss47"],second["failed_tight"],nodes)
    shared = arms["shared"]
    cost = costs(g["rows"]["moving"])
    tests.update(savings=20*cost["total"]<=13*cost["full_width"],
                 tight=shared["second"]["loss47"]["passed"]==n,
                 mse=4*sum(z*z for z in gaps["shared"])<=sum(z*z for z in gaps["moving"]),
                 both_signs=all(not shared[k]["wrong_signs"] for k in ("first","second")),
                 correct_bin=all(not shared[k]["wrong_bin"] for k in ("first","second")))
    for initial,q,fit in zip(g["rows"]["moving"],g["rows"]["shared"],g["fits"],strict=True):
        base = initial["fit"]["wide"]
        improved = fit["values"]["shared"]
        require(q["fit"]["wide"]==dict(raw=improved["raw"],r=base["r"]+improved["extra"]),
                "Different wave and estimator")
    assessment = score(public,forms,g,questions)
    tests.update(assessment["tests"])
    print(cost["savings"],health,tests)
    print(assessment["grids"]["second"]["policies"],assessment["changed"])
    finish("results.json",frozen,write,n=n,checks=health,cost=cost,arms=arms,questions=assessment,
           paired47=compare(gaps["moving"],gaps["shared"]),tests=tests,passed=all(tests.values()),
           scope="Conditional linear guarantees and numerical tests of candidate Maass states.")


if __name__=="__main__":
    run(options(__doc__).write)
