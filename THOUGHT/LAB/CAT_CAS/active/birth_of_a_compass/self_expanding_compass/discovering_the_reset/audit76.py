"""Read committed data without reevaluating the constructor or its physical scorer.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B run76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
from world76 import sources

HERE = Path(__file__).resolve().parent


def open_all():
    parent = None
    records = []
    for label in ("models76","plans76","scores76"):
        raw = (HERE/(label+".holo")).read_bytes()
        obj = json.loads(raw)["geometry"]["coordinates"]
        if parent:
            assert obj["parent"]==parent
        parent = sha256(raw).hexdigest()
        assert parent==(HERE/(label+".sha256")).read_text().strip()
        records.append(obj)
    for name,lock in records[0]["inputs"]["here"].items():
        assert sha256((HERE/name).read_bytes()).hexdigest()==lock
    return records


def inspect():
    model,design,results = open_all()
    print("register",len(model["pages"]),design["charges"])
    print("raw",sum(w is not None for pair in model["raw"] for w in pair))
    print("weak",Counter(r["reason"] for pair in model["weak"] for r in pair))
    study = Counter()
    by = defaultdict(Counter)
    comparisons = [Counter() for i in range(3)]
    example = {}
    details = defaultdict(Counter)
    for case,fit,plan,item in zip(sources(761409),model["fit"],design["proposals"],results["rows"],strict=True):
        family,width,words,_ = case
        assert item["kind"]==family
        study.update(pairs=1,parts=sum(v["parts"] for v in fit),
                     tested=sum(v["tested"] for v in fit),grammar=2*sum(width**k for k in range(1,11)),
                     fit=sum(w==rec["fit"] for w,rec in zip(words,fit)))
        proof = item["obstruction"]
        by[family].update(pairs=1,fit=int(item["recovered"]),blocked=int(bool(proof)))
        if proof:
            m,a,b = proof
            assert (a+b)%m and not any((a*sum(j==i for j in words[0])+b*sum(j==i for j in words[1]))%m
                                       for i in range(width))
        if plan is None:
            continue
        for i,(arm,proposal) in enumerate(zip(item["arms"],plan["options"],strict=True)):
            bucket = comparisons[i]
            bucket.update(states=proposal["states"],tested=proposal["tested"])
            if not arm:
                continue
            reset = sorted(h[0] for h in arm["hooks"] if h)==[1,2]
            clean = arm["miss"] is None
            bucket.update(program=1,clean=int(clean),two=int(reset),edits=arm["cost"])
            totals = Counter()
            for env,s in arm["by"].items():
                totals.update(s)
                if i==0:
                    details[env].update(s)
            bucket.update(totals)
            by[family].update({str(i)+"plans":1,str(i)+"reset":int(reset),str(i)+"good":int(clean)})
            if not i and family not in example:
                example[family] = [words,arm["hooks"],proposal["program"],arm["miss"]]
    print("study",dict(study))
    for name,x in by.items():
        print(name,dict(x))
    for i,x in enumerate(comparisons):
        print("arm",i,dict(x))
    for env,x in details.items():
        print(env,dict(x))
    for name,x in example.items():
        print("example",name,x)


if __name__=="__main__":
    inspect()
