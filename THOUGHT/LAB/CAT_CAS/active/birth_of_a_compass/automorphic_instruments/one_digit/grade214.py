"""Score the frozen sparse-wave forecasts, endpoint choices, controls and supplemental search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from math import sqrt

from audit_reflect212 import score
from band214 import check, committed, finish, options, pins, require
from gas_gap208 import numbers
from panel_audit214 import DATA, SRC as PANEL, identities, panel, references, search_cost
from select214 import ARMS, select
from shift212 import PROBES, P
from verify_shift212 import EPS, T, relative
from weights214 import EARLY, LATE

PREFIX = (EARLY+LATE)[:-1]
CONTROLS = ("step5","step6","step7")
SRC = (*PANEL,"grade214.py","shift212.py","audit_reflect212.py","gas_gap208.py","gas_boxes208.py",
       "verify_shift212.py","WaveGuide.lean","QUEUE214.md")


def compare(point,targets):
    require(len(targets)==2 and len(point)==7,"Site or mesh missing")
    squares = [[relative(w,t) for w,t in zip(point,ref,strict=True)] for ref in targets]
    worst = list(map(max,zip(*squares,strict=True)))
    return dict(by_mesh=[sqrt(float(max(mesh))) for mesh in squares],
                errors=[sqrt(float(x)) for x in worst],maximum=sqrt(float(max(worst))),
                lost=[e>=T*T for e in worst],within={k:max(worst)<=e*e for k,e in EPS.items()})


def verdict(pred,metric,passed):
    answers = {}
    for k,label in pred["answers"].items():
        wrong = (label=="pass" and pred["choice"] not in passed) or (label=="fail" and bool(passed))
        outcome = ("wrong_"+label if wrong else label)
        answers[k] = dict(forecast=label,actual=outcome,
                          credit=outcome if metric["within"][k] else "bad_premise")
    return answers


def measure(i,sparse,choice,dense,row,weights,targets,bad):
    idx = row["index"]
    require(idx==weights["index"] and i==sparse["packet"],"Mismatched packet")
    out = dict(packet=i,index=idx,reference_fault=idx in bad,abstained=sparse["abstained"],
               nodes=row["nodes"],match=row["match"],dense=bool(row["gas"] and max(row["gas"])<1e-5))
    if sparse["abstained"]:
        return out
    require(len(targets)==2 and all(len(numbers(v))==7 for v in targets),"Invalid targets")
    w = sparse["fit"]["weights"]
    coeff = {str(p):score(w[P.index(p)],weights["values"][str(p)]) for p in (*PREFIX,163)}
    missed = [int(p) for p,e in coeff.items() if "standard" not in e["within"]]
    guides = dict(sparse["forecasts"],dense=dense["ratios"])
    metrics = {k:compare(guides[k],targets) for k in ARMS}
    products = {str(p):compare(sparse["products"][str(p)],targets) for p in PROBES}
    passed = [p for p in PROBES if not any(products[str(p)]["lost"])]
    decisions = {}
    for k in ARMS:
        frozen = choice[k]
        require(select(sparse,guides[k])==frozen,"Unreproducible guide")
        decisions[k] = dict(choice=frozen["choice"],unresolved=frozen["unresolved"],
                            answers=verdict(frozen,metrics[k],passed))
    require(out["dense"]==(not any(metrics["dense"]["lost"])),"Dense gas mismatch")
    grids = sparse["grids"]
    losses = {name:metrics[name]["lost"]==grids[name]["lost"] for name in CONTROLS}
    losses["raw"] = metrics["raw"]["lost"]==[False]*6+[True]
    out.update(faults=sparse["fit"]["faults"],coeff=coeff,missed=missed,grids=grids,gas=metrics,
               expected_loss=losses,products=products,passed=passed,decisions=decisions)
    return out


def menu(good,k):
    chosen = [r["decisions"][k] for r in good]
    count = sum(a["choice"] in r["passed"] for r,a in zip(good,chosen,strict=True))
    lost = [r["packet"] for r,a in zip(good,chosen,strict=True) if r["passed"] and a["choice"] not in r["passed"]]
    decisions = {}
    for key in EPS:
        labels = [a["answers"][key] for a in chosen]
        totals = {state:dict(Counter(l[state] for l in labels)) for state in ("forecast","actual","credit")}
        totals["correct"] = sum(totals["credit"].get(s,0) for s in ("pass","fail"))
        totals["errors"] = [r["packet"] for r,l in zip(good,labels,strict=True) if l["actual"].startswith("wrong")]
        totals["open"] = [r["packet"] for r,l in zip(good,labels,strict=True) if l["forecast"]=="open"]
        decisions[key] = totals
    return dict(guided=count,lost=lost,choices=dict(Counter(str(a["choice"]) for a in chosen)),
                unresolved=sum(a["unresolved"] for a in chosen),decisions=decisions)


def summarize(rows):
    n = len(rows)
    good = [r for r in rows if not r["abstained"] and not r["reference_fault"] and not r["faults"]]
    require(good,"No usable guides")
    def passed(test):
        return sum(bool(test(r)) for r in good)
    def failures(test):
        return [r["packet"] for r in good if not test(r)]
    arms = {}
    for k in ARMS:
        arms[k] = dict(maximum=max(r["gas"][k]["maximum"] for r in good),
                       maximum_final=max(r["gas"][k]["errors"][-1] for r in good),
                       bad=failures(lambda r:r["gas"][k]["within"]["quarter"]),
                       passes=passed(lambda r:not any(r["gas"][k]["lost"])),
                       site_losses=[passed(lambda r:r["gas"][k]["lost"][j]) for j in range(7)],
                       **menu(good,k))
    loss_exceptions = {k:failures(lambda r:r["expected_loss"][k]) for k in (*CONTROLS,"raw")}
    def final(k):
        return arms[k]["maximum_final"]
    wins = {k:passed(lambda r:r["gas"]["primary"]["errors"][-1]<r["gas"][k]["errors"][-1])
            for k in ("short","raw","unit","dense","reverse")}
    fixed = {str(p):passed(lambda r:p in r["passed"]) for p in PROBES}
    oracle = passed(lambda r:r["passed"])
    primary = arms["primary"]
    require(oracle==primary["guided"]+len(primary["lost"]),"Oracle drift")
    small = primary["decisions"]["quarter"]
    prime_errors = {str(p):dict(maximum=max(r["coeff"][str(p)]["worst"] for r in good),
                             missed=failures(lambda r:p not in r["missed"])) for p in (*PREFIX,163)}
    def through(r):
        return not set(r["missed"]).intersection(PREFIX)
    def joint(r):
        return r["nodes"] and r["dense"] and through(r) and r["gas"]["primary"]["within"]["quarter"]
    grids = {}
    for g in ("adaptive",*CONTROLS):
        values = [r["grids"][g] for r in rows if not r["abstained"]]
        grids[g] = dict(counts=dict(Counter(str(v["n"]) for v in values)),heights=sum(v["n"] for v in values),
                        entries=sum(v["kernel_entries"] for v in values))
    full = len(good)==n
    tests = dict(dense_nodes=passed(lambda r:r["nodes"] and r["dense"])==n,
                 through157=passed(through)==n,miss163=bool(prime_errors["163"]["missed"]),
                 budget=full and max(map(int,grids["adaptive"]["counts"]))<=192,
                 raw=full and not loss_exceptions["raw"],strides=full and not any(loss_exceptions[s] for s in CONTROLS),
                 quarter=full and not primary["bad"],thousand=final("raw")>=1000*final("primary"),
                 short=final("primary")<final("short"),reversal=final("reverse")>final("raw"),
                 gain=primary["guided"]>max(fixed.values()),oracle=len(primary["lost"])<=1,
                 decisions=10*small["correct"]>=9*n,honest=not small["errors"])
    return dict(n=n,eligible=len(good),abstentions=[r["packet"] for r in rows if r["abstained"]],
                invalid=[r["packet"] for r in rows if not r["abstained"] and (r["reference_fault"] or r["faults"])],
                nodes=passed(lambda r:r["nodes"]),dense_nodes=passed(lambda r:r["nodes"] and r["dense"]),
                through157=passed(through),quarter=passed(lambda r:r["gas"]["primary"]["within"]["quarter"]),
                joint=passed(joint),arms=arms,loss_exceptions=loss_exceptions,final_wins=wins,
                reduction=final("raw")/final("primary"),primes=prime_errors,fixed=fixed,oracle=oracle,
                grids=grids,tests=tests)


def run(write):
    committed("matches","extra_matches","fourths","extra_fourths","queue","selection")
    src = pins(*SRC)
    data = {k:check(k+".json") for k in DATA}
    ordered,lookup,refs,health = references(data)
    cost = search_cost(data)
    report = {}
    for name in ("registered","supplemented"):
        d,sparse,choices,dense = panel(data,name=="supplemented")
        roots = identities(d,ordered,lookup,refs)
        bad = {v[0] for v in health["faults"]}
        rows = [measure(i,s,c,t,r,w,lookup[r["index"]]["ratios"],bad) for i,(s,c,t,r,w) in
                enumerate(zip(sparse,choices,dense,roots["rows"],d["weights"]["rows"],strict=True))]
        summary = summarize(rows)
        report[name] = dict(summary=summary,rows=rows,roots=roots)
        print(name,summary["joint"],summary["arms"]["primary"]["guided"],summary["oracle"],summary["tests"])
    print("Reference checks",health)
    finish("results.json",src,write,health=health,cost=cost,report=report,
           scope="All admissions retained. Supplemental search receives no primary credit. "
                 "Gas uses exact squared comparisons on stored predictions and both decimal meshes.")


if __name__=="__main__":
    run(options(__doc__).write)
