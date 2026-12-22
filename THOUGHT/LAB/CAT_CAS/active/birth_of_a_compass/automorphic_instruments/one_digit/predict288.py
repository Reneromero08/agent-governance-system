"""Learn missing cells of a ternary partition, never calling held-out products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh predict288.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict conditional rival partitions for measurement choice
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from random import Random
import sys

from design282 import check,pin,save
from blocks288 import PLAN, PANELS, TESTS, describe, families, measured, public
from instrument287 import archive
from relay286 import Eigen, digest, envelope, open_record, torch, transition
from choose287 import TYPE as PARENT_TYPE
from verify280 import NEW

PARENT = "b34cbef4d0f074ad94db2c18e5cfcb504e2d7ae59f48cf582956743863d6700c"
TYPE = "compass.primon288.partition.v1"


def isotonic(rows):
    # Pool adjacent violations. Stepwise left extrapolation at interior gaps.
    blocks = []
    for x,group in groupby(sorted(rows),key=lambda t:t[0]):
        bits = [b for _,b in group]
        blocks.append((x,sum(bits),len(bits)))
        while len(blocks)>1:
            x1,s1,n1 = blocks[-2]
            _,s2,n2 = blocks[-1]
            if s1*n2<=s2*n1:
                break
            blocks[-2:] = [(x1,s1+s2,n1+n2)]
    if blocks[0][1]*2 >= blocks[0][2]:
        return Fraction(0)
    return next((x for x,s,n in blocks if 2*s>=n),None)


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(288)
    read = archive()
    model = Eigen()
    parent = open_record(Path("relay287.holo").read_bytes(),PARENT,PARENT_TYPE)["weights"]
    boxes = public(read,range(76))
    train = [(a,b,k) for a,ids in families(PANELS[0]) for b in ids for k in TESTS]
    Random(288).shuffle(train)
    check(len(set(train))==len(train)==4332 and max(max(a,b) for a,b,k in train)<38,"split")
    answers = [measured(read,(a,b),k) for a,b,k in train]
    features = [describe(boxes[a],boxes[b],k) for a,b,k in train]
    threshold = isotonic([(x,abs(y)) for (_,x,_),y in zip(features,answers,strict=True)])
    def fit(labels):
        model.restore(parent)
        for (_,_,tokens),y in zip(features,labels,strict=True):
            model.update(model([tokens])[0],float(abs(y)),False)
        return model.export()
    learned = fit(answers)
    changed = [k for k in parent if parent[k]!=learned[k]]
    check(any(k.startswith("core.") for k in changed),"no core update")
    state = dict(weights=learned,parent=PARENT,plan=pin(PLAN),steps=len(train),
                 encoder=pin("blocks288.py"),decision="round nonzero probability and use contrast sign")
    raw = envelope(TYPE,state,[transition({},state,"predict-partition",0)],
                   "Predict reply classes before exploring their intersections")
    shuffled = answers.copy()
    Random(289).shuffle(shuffled)
    sham = fit(shuffled)
    # Everything passed to the following inference calls comes from singletons.
    pairs = [(a,b) for panel in PANELS[1:] for a,ids in families(panel) for b in ids]
    check(len(set(pairs))==len(pairs)==362 and min(min(t) for t in pairs)>=38,"holdout")
    views = [describe(boxes[a],boxes[b],k) for a,b in pairs for k in TESTS]
    def predict(weights):
        model.restore(weights)
        with torch.no_grad():
            scores = model([v[2] for v in views])
        check(torch.isfinite(scores).all().item(),"prediction")
        return [s*int(p>=.5) for (s,_,_),p in zip(views,scores.tolist(),strict=True)]
    forecasts = dict(sign=[s for s,_,_ in views],margin=[s*int(x>1) for s,x,_ in views],
                     isotonic=[s*int(threshold is not None and x>=threshold) for s,x,_ in views],
                     sham=predict(sham),learner=predict(learned))
    check(forecasts["learner"]==predict(open_record(raw,digest(raw),TYPE)["weights"]),"round trip")
    forecasts["frozen"] = predict(parent)
    check(model.export()==parent and pin("relay287.holo")==PARENT,"restore")
    files = ["blocks288.py","predict288.py","instrument287.py","relay286.py","choose287.py",
             "verify280.py","design282.py","../../knowability_reports/reflex.py",
             "../../self_expanding_compass/geometry.py"]+NEW+[
             "../../../../../EIGEN_HOLO/eigen_buddy/core/"+k+".py"
             for k in ("engine","attention","curvature","phase")]
    return raw,dict(inputs={f:pin(f) for f in files},plan=pin(PLAN),policy=digest(raw),
                    parent=PARENT,bytes=len(raw),changed=changed,torch=str(torch.__version__),
                    training=[[*row,v] for row,v in zip(train,answers,strict=True)],
                    threshold=str(threshold),pairs=pairs,
                    predictions={m:[v[j:j+6] for j in range(0,len(v),6)] for m,v in forecasts.items()})


if __name__=="__main__":
    raw,data = run()
    out = Path("relay288.holo")
    if sys.argv[1:]==["--write"]:
        with out.open("xb") as f:
            f.write(raw)
    check(out.read_bytes()==raw,"policy replay")
    save("sealed288.json",data)
    print(data["policy"],len(data["training"]),len(data["pairs"]))
