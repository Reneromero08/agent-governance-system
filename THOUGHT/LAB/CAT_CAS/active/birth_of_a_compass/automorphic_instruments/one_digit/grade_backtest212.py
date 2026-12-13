"""Grade the two earlier bands against both stored direct meshes and track exclusions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade_backtest212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q

from band212 import check, committed, finish, options, pins, require
from backtest212 import inputs, BANDS, older, digitbase
from bracket212 import PROBES, numbers, ratios, align
from verify_shift212 import EPS, relative, wave_box, decide

SRC = ("grade_backtest212.py","BACKTEST212.md","backtest212.py","bracket212.py","batch210.py",
       "grade_shift212.py","verify_shift212.py","gas_gap208.py","gas_boxes208.py","gas196.py",
       "score198.py","backtest.json")


def score(b,rows):
    read = inputs(b)
    packets = read("eleven.json")["packets"]
    forms = align(read("catalogue.json")["forms"],packets,11)
    wave = read("predictions.json")["rows"]["fixed"]
    reference = {v["index"]:v["ratios"] for v in read("direct.json")["forms"]}
    evidence = read("results.json")
    bad = {v[0] for v in evidence["legacy"]["checks"]["faults"]}
    require(evidence["tests"]["catalogue"] and bad==({17} if b==210 else set()),"Changed reference checks")
    require(len(rows)==len(reference)==len(forms),"Lost reference")
    for i,(r,f,w,old) in enumerate(zip(rows,forms,wave,evidence["gas"]["rows"],strict=True)):
        idx = f["index"]
        require(i==r["packet"] and idx==old["index"] and r["band"]==b,"Identity")
        targets = reference[idx]
        truth = list(map(numbers,targets))
        require(len(targets)==2 and ratios(w["ratios"],truth)["by_mesh"]==old["wave"],"Different wave")
        error = max(relative(x,y) for t in targets for x,y in zip(w["ratios"],t,strict=True))
        box = wave_box(w["ratios"],r["fit"]["weights"])
        choice = r["guide"]["choice"]
        lo,hi = box[choice]
        other = min(a for p,(a,c) in box.items() if p!=choice)
        require(hi<other and list(map(str,(lo,hi,other)))==r["bracket"],"Choice not reproducible")
        products = r["guide"]["points"]
        require(set(map(int,products))==set(PROBES),"Missing products")
        raw = {p:ratios(values,truth) for p,values in products.items()}
        ok = [p for p in PROBES if raw[str(p)]["maximum"]<1e-5]
        answers = {}
        for k,e in EPS.items():
            label = decide(lo,hi,e)[0]
            require(label==r["decisions"][k],"After-the-fact decision")
            outcome = ("bad_premise" if error>e*e else "open" if label=="open" else
                       "wrong_pass" if label=="pass" and choice not in ok else
                       "wrong_fail" if label=="fail" and ok else label)
            answers[k] = outcome
        yield dict(packet=i,band=b,index=idx,retry=r["retry"],valid=idx not in bad and not r["fit"]["faults"],
                   choice=choice,scores=raw,passed=ok,answers=answers,error2=str(error))


def summarize(rows,primary):
    good = [r for r in rows if r["valid"] and not (primary and r["retry"])]
    def name(r):
        return [r["band"],r["packet"]]
    losses = [name(r) for r in good if r["passed"] and r["choice"] not in r["passed"]]
    fixed = {str(p):sum(p in r["passed"] for r in good) for p in PROBES}
    guide = sum(r["choice"] in r["passed"] for r in good)
    statuses = {k:dict(Counter(r["answers"][k] for r in good)) for k in EPS}
    exceptions = {k:[name(r)+[r["answers"][k]] for r in good if r["answers"][k] not in ("pass","fail")] for k in EPS}
    return dict(total=len(rows),eligible=len(good),withdrawn=[name(r) for r in rows if primary and r["retry"]],
                invalid=[name(r) for r in rows if not r["valid"]],guided=guide,oracle=guide+len(losses),lost=losses,
                fixed=fixed,best=max(fixed.values()),counts=statuses,exceptions=exceptions)


def run(write):
    committed("backtest")
    keys = ("results","direct","catalogue","eleven","predictions")
    src = dict(pins(*SRC),**digitbase.pins(*older(keys),"t210_retry.json"))
    prior = check("backtest.json")["rows"]
    rows = [x for b in BANDS for x in score(b,[r for r in prior if r["band"]==b])]
    require(len(rows)==len(prior)==65,"Incomplete backtest")
    grades = {}
    for k in (*BANDS,"pool"):
        panel = [r for r in rows if k=="pool" or r["band"]==k]
        grades[str(k)] = {v:summarize(panel,v=="original") for v in ("original","supplemented")}
        z = grades[str(k)]["supplemented"]
        print(k,"eligible",z["eligible"],"guided",z["guided"],"best",z["best"],"oracle",z["oracle"],z["counts"])
    g = grades["pool"]["supplemented"]
    tags = g["counts"]["quarter"]
    ok = dict(gain=g["guided"]>g["best"],oracle=len(g["lost"])<=1,
              coverage=10*(tags.get("pass",0)+tags.get("fail",0))>=9*g["eligible"],
              honest=not any(k.startswith("wrong") for k in tags))
    print("Tests",ok)
    finish("back_grade.json",src,write,rows=rows,grades=grades,tests=ok,
           scope="New fitted products on two earlier panels, previously scored waves and original quarantine. "
                 "One fit and ten products per state plus the wave, using the same public data.")


if __name__=="__main__":
    run(options(__doc__).write)
