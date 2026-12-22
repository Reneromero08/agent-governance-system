"""Freeze routes from visible means before requesting any holdout products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh choose287.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose the next single-source falsification measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from itertools import permutations
from pathlib import Path
from random import Random
import json
import sys

from design282 import check, pin, save
from instrument287 import ACTIONS, Q, SPLITS, archive, context, query, simple, tokens, verify
from relay286 import Eigen, KIND, digest, envelope, open_record, torch, transition, LAB
from verify280 import NEW

PLAN = LAB/"_research/gates/primon-invariant/001.plan.json"
PARENT = "c22b54dff2ebd2c2767e28ce0575a7d989200670335e10b9833c2a58712ded1e"
TYPE = "compass.primon287.next.v1"


def examples(read):
    rng = Random(287)
    pairs = list(permutations(SPLITS[0],2))
    rng.shuffle(pairs)
    data = []
    for pair in pairs:
        boxes = context(read,pair)
        for k in rng.sample(range(6),2):
            _,bit = verify(boxes,k,query(read,pair,k))
            data.append([*pair,k,bit])
    check(len(data)==2812,"training ledger")
    return data


def train(model,start,events,read,sham):
    model.restore(start)
    labels = [e[-1] for e in events]
    if sham:
        Random(288).shuffle(labels)
    for (a,b,k,_),bit in zip(events,labels,strict=True):
        score = model([tokens(context(read,(a,b)),k)])[0]
        model.update(score,float(bit),False)
    return model.export()


def propose(model,inputs):
    with torch.no_grad():
        scores = model(inputs).reshape(-1,6)
        check(torch.isfinite(scores).all().item(),"nonfinite")
        return scores.argmax(1).tolist()


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(287)
    model = Eigen()
    start = open_record(Path("relay286.holo").read_bytes(),PARENT,KIND)["weights"]
    read = archive()
    events = examples(read)
    learned = train(model,start,events,read,False)
    changed = [k for k in start if start[k]!=learned[k]]
    check(any(k.startswith("core.") for k in changed),"no core update")
    state = dict(weights=learned,parent=PARENT,steps=len(events),plan=pin(PLAN),
                 actions=ACTIONS,encoder=pin("instrument287.py"))
    raw = envelope(TYPE,state,[transition({},state,"choose-test",0)],
                   "choose a product pair, Compass alone verifies the interval")
    sham = train(model,start,events,read,True)
    # This part only uses the three singleton readings, never query().
    rng = Random(289)
    cases = [pair for ids in SPLITS[1:] for pair in permutations(ids,2)]
    boxes = [context(read,p) for p in cases]
    inputs = [tokens(x,k) for x in boxes for k in range(6)]
    routes = dict(sham=propose(model,inputs))
    model.restore(learned)
    actions = propose(model,inputs)
    model.restore(open_record(raw,digest(raw),TYPE)["weights"])
    routes["learner"] = propose(model,inputs)
    check(routes["learner"]==actions,"policy round trip")
    model.restore(start)
    routes["frozen"] = propose(model,inputs)
    check(model.export()==start and pin("relay286.holo")==PARENT,"restore parent")
    rows = []
    for n,(pair,x) in enumerate(zip(cases,boxes,strict=True)):
        picks = {name:row[n] for name,row in routes.items()}
        rows.append(dict(pair=pair,visible=x,picks=dict(**picks,**simple(x),uniform=rng.randrange(6))))
    deps = ["instrument287.py","choose287.py","relay286.py","verify280.py","design282.py",
            "../../knowability_reports/reflex.py","../../self_expanding_compass/geometry.py"] + NEW
    deps += ["../../../../../EIGEN_HOLO/eigen_buddy/core/"+n+".py"
             for n in ("engine","phase","attention","curvature")]
    return raw,dict(inputs={f:pin(f) for f in deps},plan=pin(PLAN),parent=PARENT,
                    policy=digest(raw),bytes=len(raw),scale=Q,parameters=sum(t.numel() for t in model.parameters()),
                    changed=changed,rows=rows,training=events,torch=str(torch.__version__))


if __name__=="__main__":
    raw, data = run()
    out = Path("relay287.holo")
    if sys.argv[1:]==["--write"]:
        with out.open("xb") as f:
            f.write(raw)
    check(out.read_bytes()==raw,"checkpoint mismatch")
    save("sealed287.json",data)
    print(len(data["training"]),len(data["rows"]),data["parameters"],data["policy"])
