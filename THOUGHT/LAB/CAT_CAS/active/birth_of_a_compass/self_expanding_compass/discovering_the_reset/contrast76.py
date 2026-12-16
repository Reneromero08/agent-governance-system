"""Lock one-sided designs, then draw new deployments and try to refute them.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B contrast76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from subprocess import check_output
import sys
import json
from world76 import sources,value
from audit76 import open_all
from score76 import trials,inst

HERE = Path(__file__).resolve().parent
PARENT = "f8d98d08093b735a2378082f3321f13d8b5091c0af000ed95b9fe52ddeb576a3"


def freeze(name,data,mode):
    raw = json.dumps(data,sort_keys=True,separators=(",",":")).encode()+b"\n"
    path = HERE/name
    if mode=="record" and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    assert path.read_bytes()==raw
    return json.loads(raw),sha256(raw).hexdigest()


def evaluate(case,p,d):
    kind,width,laws,key = case
    assert p["laws"]==laws
    x0 = p["menu"][0]
    old = {(n,tuple(b)) for n,_,b in trials(key)}
    stats = defaultdict(Counter)
    rng = Random(key+33)
    example = None
    for name,env,buttons in trials(key+76173281):
        m,_ = env
        x = [buttons[i] for i in x0]
        signal = [value(w,x,m) for w in p["laws"]]
        s = stats[name]
        s.update(panels=1,repeat=int((name,tuple(buttons)) in old))
        for side in (0,1):
            for arm in ("settings","control"):
                s[arm+"_eligible"] += 1
                for c in d["candidates"]:
                    # Keep a full three-reading window, even if an arm
                    # compares its two additional settings directly.
                    def measure(a):
                        return signal[side] if a is None else value(laws[side],inst(width,a,signal,env),m)
                    obs = [signal[side]]+[measure(a) for a in c[arm]]
                    labels = dict(zip(sorted(set(obs)),rng.sample(range(30000),len(set(obs)))))
                    r = [labels[z] for z in obs]
                    s[arm+"_cost"] += 3
                    if arm=="control" and not c["fixed"]:
                        continue
                    if r[1]!=r[2]:
                        assert side!=c["reject"]
                        s[arm+"_hit"] += 1
                        if arm=="settings" and example is None:
                            example = dict(commands=buttons,group=name,original=x0,case=side,
                                           reject=c["reject"],settings=c[arm],anonymous=r)
                        break
    return dict(kind=kind,stats=stats,example=example)


def run(mode):
    base = (HERE/"plans76.holo").read_bytes()
    assert sha256(base).hexdigest()==PARENT
    targets = {i:p for i,p in enumerate(open_all()[1]["proposals"])
               if p and p["options"][0]["program"] is None}
    assert len(targets)==24
    jobs = [[len(p["menu"][0]),p["laws"]] for p in targets.values()]
    program = HERE/"side76.py"
    designs = json.loads(check_output([sys.executable,"-IB",str(program)],input=json.dumps(jobs),text=True))
    inputs = {k:sha256((HERE/k).read_bytes()).hexdigest() for k in
              ("contrast.md","contrast76.py","side76.py","audit76.py")}
    packet,tag = freeze("contrast_plans76.json",dict(parent=PARENT,inputs=inputs,plans=designs),mode)
    assert packet["plans"]==designs
    # Every deployment call is after the seal.
    cases = list(sources(761409))
    rows = [evaluate(cases[i],p,d) for (i,p),d in zip(targets.items(),packet["plans"],strict=True)]
    _,receipt = freeze("contrast_scores76.json",dict(parent=tag,rows=rows),mode)
    totals = defaultdict(Counter)
    for d,r in zip(designs,rows,strict=True):
        for group in ("all",r["kind"]):
            b = totals[group]
            b.update(designs=1,rows=d["rows"],witness=len(d["candidates"]),
                     any=bool(d["candidates"]),successful=r["example"] is not None)
            for s in r["stats"].values():
                b.update(s)
    for k,v in totals.items():
        print(k,dict(v))
    for kind in ("obstructed","skew"):
        print(kind,next((r["example"] for r in rows if r["kind"]==kind and r["example"]),None))
    print(tag,receipt)


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
