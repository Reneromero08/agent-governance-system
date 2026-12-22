"""Use the Compass native Eigen reader in isolation. It cannot change the analytic test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh relay286.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared Hecke data across gas, space and complex angles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional arithmetic readout and finite angular transforms
"""
from itertools import combinations
from pathlib import Path
from math import atan2,cos,sin
import json
import sys

import torch
from design282 import check,pin,save
LAB = Path(__file__).resolve().parents[5]
REPORTS = LAB/"CAT_CAS/active/birth_of_a_compass/knowability_reports"
sys.path[:0] = [str(REPORTS),str(LAB)]
from reflex import Eigen
from geometry import envelope,transition,digest,open_record

KIND = "compass.primon286.sign.v1"
ADDRESSES = ((2,1),(3,2),(4,1))
PAIRS = tuple(combinations(range(3),2))


def features(gas,i,j):
    def prime(index):
        a,b = ADDRESSES[index]
        x,d = gas["mu"][index],gas["d"][index]
        theta = 4*atan2(b,a)
        return [1.,a/5,b/5,cos(theta)/2,sin(theta)/2,x/3,d/3,abs(d)/3]
    return [prime(i),prime(j),[0.,i/3,j/3,1.,0.,0.,0.,1.]]


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(286)
    model = Eigen()
    start = model.export()
    rows = json.loads(Path("sealed286.json").read_bytes())["rows"]
    grade = json.loads(Path("score286.json").read_bytes())["rows"]
    def samples(batch):
        return [features(r["gas"],i,j) for r in batch for i,j in PAIRS]
    held = samples(rows[38:])
    with torch.no_grad():
        cold = model(held).tolist()
    updates = []
    for b,r in enumerate(rows[:38]):
        for e,(i,j) in enumerate(PAIRS):
            y = model([features(r["gas"],i,j)])[0]
            label = grade[b]["signs"][e]
            check(abs(label)==1,"ambiguous training response")
            target = float(label>0)
            updates.append([float(y.detach()),int(target)])
            model.update(y,target,False)
    final = model.export()
    changed = [k for k in start if start[k]!=final[k]]
    check(any(k.startswith("core.") for k in changed),"core unchanged")
    state = dict(weights=final,inputs="two signed gas splits, no product",steps=len(updates))
    raw = envelope(KIND,state,[transition({},state,"sign-prediction",0)],
                   "propose an edge sign, leave acceptance to the interval reader")
    with torch.no_grad():
        warm = model(held).tolist()
    model.restore(start)
    with torch.no_grad():
        check(model(held).tolist()==cold,"restore cold")
    restored = open_record(raw,digest(raw),KIND)
    model.restore(restored["weights"])
    with torch.no_grad():
        check(model(held).tolist()==warm,"round trip")
    model.restore(start)
    check(model.export()==start,"return")
    direct = [int(r["gas"]["d"][i]*r["gas"]["d"][j]>0) for r in rows[38:] for i,j in PAIRS]
    # Evaluation labels are never passed to model.update.
    expected = [int(x>0) for r in grade[38:] for x in r["signs"]]
    def score(probs):
        return dict(correct=sum((p>=.5)==y for p,y in zip(probs,expected,strict=True)),
                    mse=sum((p-y)**2 for p,y in zip(probs,expected,strict=True))/len(expected))
    preds = dict(cold=cold,warm=warm,direct=direct)
    files = ["relay286.py","score286.json","sealed286.json","../../knowability_reports/reflex.py",
             "../../self_expanding_compass/geometry.py"]+[
                "../../../../../EIGEN_HOLO/eigen_buddy/core/"+n+".py"
                for n in ("engine","phase","attention","curvature")]
    results = dict(inputs={k:pin(k) for k in files},kind=KIND,hash=digest(raw),bytes=len(raw),
                   changes=changed,training=updates,params=sum(v.numel() for v in model.parameters()),
                   grades={k:score(v) for k,v in preds.items()},answers=expected,forecasts=preds,
                   replayed=True,restored=True)
    return results,raw


if __name__=="__main__":
    data,raw = run()
    print(data["grades"],data["params"],data["bytes"])
    path = Path("relay286.holo")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"holo replay")
    save("relay286.json",data)
