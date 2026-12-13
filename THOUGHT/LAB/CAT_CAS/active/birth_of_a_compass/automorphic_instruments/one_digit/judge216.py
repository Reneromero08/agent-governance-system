"""Grade every prefix, disk decision and switch against the same two meshes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh judge216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from math import sqrt

from band216 import check, committed, finish, options, pins, require
from budget214 import LIMIT
import grade216
from policy216 import ARMS
from shift212 import PROBES
from verify_shift212 import T, relative

SRC = ("judge216.py","results.json",*grade216.SRC)
METHODS = ("baseline",*ARMS)


def joint(p,passed,missed):
    return p in passed and all(x>p for x in missed)


def classify(rule,p):
    return "pass" if p in rule["inside"] else "fail" if p in rule["outside"] else "open"


def decisions(pol,arm,values,wave,targets,baseline,selected):
    rule = pol["disks"][arm]
    radii = list(map(Q,pol["disks"]["radii"]))
    errors,open_cells,open_products,bad_cells,bad_products = [],[],[],[],[]
    bad_menus,omitted = [],[]
    for m,mesh in enumerate(targets):
        for j,(w,y,r) in enumerate(zip(wave,mesh,radii,strict=True)):
            inside = relative(w,y)<=LIMIT**2 if arm=="uniform" else relative(y,w)<=r*r
            if not inside:
                errors.append([m,j])
        for p in PROBES:
            cells = rule["cells"][str(p)]
            passes = [v<T*T for v in values[p][m]]
            for j,(label,actual) in enumerate(zip(cells,passes,strict=True)):
                if label=="open":
                    if m==0:
                        open_cells.append([p,j])
                elif (label=="inside")!=actual:
                    bad_cells.append([m,p,j,label])
            label = classify(rule,p)
            if label=="open":
                if not m:
                    open_products.append(p)
                if all(passes):
                    omitted.append([m,p])
            elif (label=="pass")!=all(passes):
                bad_products.append([m,p,label])
        menu = any(max(values[p][m])<T*T for p in PROBES)
        if rule["menu"]!="open" and (rule["menu"]=="pass")!=menu:
            bad_menus.append(m)
    require(not (bad_cells or bad_products or bad_menus) or errors,"False certificate on a valid premise")
    require(rule["chosen"]==classify(rule,baseline),"Inconsistent baseline status")
    require(selected==min([baseline,*rule["inside"]]),"Nonminimal rule")
    return dict(valid=not errors,misses=errors,open_cells=open_cells,open_products=open_products,
                omitted_passes=omitted,bad_cells=bad_cells,bad_products=bad_products,bad_menus=bad_menus,
                menu=rule["menu"],original=rule["chosen"],chosen=classify(rule,selected),
                certified=not errors and selected in rule["inside"])


def grade(row,s,pol,targets):
    i = row["packet"]
    if row["abstained"]:
        return dict(packet=i,abstained=True)
    require(i==s["packet"]==pol["packet"] and len(targets)==2 and all(len(m)==7 for m in targets),
            "Packet or sites missing")
    wave = s["forecasts"]["primary"]
    quarter = all(relative(x,y)<LIMIT**2 for m in targets for x,y in zip(wave,m,strict=True))
    v = {p:[[relative(x,y) for x,y in zip(s["products"][str(p)],m,strict=True)] for m in targets]
         for p in PROBES}
    worst = {p:max(map(max,loss)) for p,loss in v.items()}
    passed = [p for p in PROBES if worst[p]<T*T]
    require(passed==row["passed"],"Gas disagreement")
    missed = row["missed"]
    ok = [p for p in passed if joint(p,passed,missed)]
    base = pol["original"]
    require(base==row["decisions"]["primary"]["choice"],"Rechosen gas optimum")
    choices = dict(baseline=base,**pol["outputs"])
    tests = {k:decisions(pol,k,v,wave,targets,base,choices[k]) for k in ARMS}
    eligible = row["nodes"] and not row["reference_fault"] and not row["faults"]
    results = {}
    for k,p in choices.items():
        increased = worst[p]>worst[base]
        raw,combined = p in passed,p in ok
        results[k] = dict(p=p,gas=raw,joint=combined,full=raw and not missed,
                          ppm=1e6*sqrt(float(worst[p])),increased=increased,
                          changed=p!=base,used_misses=[j for j in missed if j<=p])
        if k!="baseline":
            require(p<=base and (p==base or not tests[k]["valid"] or raw),"Unsafe shorter choice")
            if tests[k]["valid"] and base in passed:
                crossing = any(p<j<=base for j in missed) and not any(j<=p for j in missed)
                require(crossing==(combined and base not in ok),"Boundary crossing mismatch")
    return dict(packet=i,abstained=False,index=row["index"],eligible=eligible,dense=row["dense"],quarter=quarter,
                passed=passed,available=ok,missed=missed,disks=tests,results=results)


def summarize(rows):
    active = [r for r in rows if not r["abstained"]]
    good = [r for r in active if r["eligible"]]
    def ids(sample,pred):
        return [r["packet"] for r in sample if pred(r)]
    out = {}
    for k in METHODS:
        result = lambda r:r["results"][k]
        def counts(panel):
            return {key:len(ids(panel,lambda r:result(r)[key])) for key in ("gas","joint","full")}
        table = dict(raw=counts(active),credited=counts(good),choices=dict(Counter(str(result(r)["p"]) for r in active)),
                     switches=ids(active,lambda r:result(r)["changed"]),
                     increases=ids(active,lambda r:result(r)["increased"]))
        for key in ("gas","joint"):
            table[key+"_gains"] = ids(good,lambda r:result(r)[key] and not r["results"]["baseline"][key])
            table[key+"_losses"] = ids(good,lambda r:not result(r)[key] and r["results"]["baseline"][key])
            table[key+"_regret"] = ids(good,lambda r:r["passed" if key=="gas" else "available"] and not result(r)[key])
        if k in ARMS:
            d = lambda r:r["disks"][k]
            for name in ("menu","original","chosen"):
                table[name] = dict(Counter(d(r)[name] for r in active))
                table[name+"_open"] = ids(active,lambda r:d(r)[name]=="open")
            table["certified"] = ids(good,lambda r:d(r)["certified"])
            table["valid_exclusions"] = ids(good,lambda r:d(r)["valid"] and d(r)["menu"]=="fail")
            table["certified_and_measured_joint"] = ids(good,lambda r:d(r)["certified"] and result(r)["joint"])
            for field in ("misses","open_cells","open_products","bad_cells","bad_products","bad_menus","omitted_passes"):
                table[field] = [[r["packet"],d(r)[field]] for r in active if d(r)[field]]
        out[k] = table
    return dict(admissions=len(rows),emitted=len(active),eligible=len(good),
                abstentions=ids(rows,lambda r:r["abstained"]),ineligible=ids(active,lambda r:not r["eligible"]),
                quarter_misses=ids(active,lambda r:not r["quarter"]),
                through157=ids(good,lambda r:all(x>157 for x in r["missed"])),
                through163=ids(good,lambda r:not r["missed"]),miss163=ids(active,lambda r:163 in r["missed"]),
                oracle=dict(gas=ids(good,lambda r:r["passed"]),joint=ids(good,lambda r:r["available"])),
                methods=out)


def tests(stats,health):
    m = stats["methods"]
    site = m["site"]
    return dict(catalogue=health["catalogue"],references=not health["faults"],
                coverage=stats["eligible"]==stats["admissions"],
                through157=len(stats["through157"])==stats["admissions"],miss163=bool(stats["miss163"]),
                quarter_emitted=not stats["quarter_misses"],site_premise=not site["misses"],
                gas_preserved=not site["gas_losses"],
                strict_gain=site["credited"]["joint"]>m["baseline"]["credited"]["joint"],
                within_one=len(site["joint_regret"])<=1)


def run(write):
    committed("results")
    src = pins(*SRC)
    data = {k:check(k+".json") for k in (*grade216.DATA,"results")}
    reference = {v["index"]:v["ratios"] for v in data["direct"]["forms"]}
    reports = {}
    for tag in grade216.PANELS:
        _,sparse,_,policies = grade216.panel(data,tag)
        values = data["results"]["report"][tag]
        rows = [grade(r,s,p,reference[r["index"]]) for r,s,p in zip(values["rows"],sparse,policies,strict=True)]
        if tag=="primary":
            for r,d in zip(rows,values["diagnostic"]["rows"],strict=True):
                if not r["abstained"]:
                    require(all(d["checks"][k]["valid"]==r["disks"][k]["valid"] for k in ARMS),
                            "Radius premise disagreement")
        summary = summarize(rows)
        reports[tag] = dict(rows=rows,summary=summary)
        print(tag,summary["emitted"],{k:v["credited"] for k,v in summary["methods"].items()},summary["oracle"])
    outcomes = tests(reports["primary"]["summary"],data["results"]["health"])
    print("Registered",outcomes)
    finish("judgment.json",src,write,report=reports,tests=outcomes,passed=all(outcomes.values()),
           scope="Joint requires a gas pass and all hidden weights through the chosen prime. "
                 "Full also requires every fitted weight through 163. Certificates cover gas only. "
                 "Raw counts include emissions. Credited counts require identity, counts, fourth and reference health.")


if __name__=="__main__":
    run(options(__doc__).write)
