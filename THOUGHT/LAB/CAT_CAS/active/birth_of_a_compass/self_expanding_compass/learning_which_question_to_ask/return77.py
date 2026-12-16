"""Seal answers for every inherited pair. Then grade with fresh button draws.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B return77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
import sys
import json
from hashlib import sha256
from collections import Counter
from subprocess import check_output
from random import Random
from itertools import product
from waves77 import HERE,KEY,packets,freeze
from audit76 import open_all
from score76 import trials,inst
from world76 import sources,value

PARENT = "f8d98d08093b735a2378082f3321f13d8b5091c0af000ed95b9fe52ddeb576a3"
OFFSET = 77102537


def pattern(x):
    if not x:
        return 0
    if len(x)==2:
        return int(x[0]!=x[1])
    a,b,c = x
    return 0 if a==b==c else 1 if a==b else 2 if a==c else 3 if b==c else 4


def evidence(case):
    # An independent upper bound for arbitrary signed strings of
    # predictions, using the original prediction-pair game only.
    _,width,laws,_ = case
    counts = [[w.count(i) for i in range(width)] for w in laws]
    for p in (2,3,5,7):
        if all(x%p==0 for v in counts for x in v):
            return dict(cap=0,clock=p,counts=counts)
    for p in (3,5,7):
        if all((x+y)%p==0 for x,y in zip(*counts)):
            return dict(cap=2,clock=p,counts=counts)
    return dict(cap=3,clock=None,counts=counts)


def exercise(case,design):
    _,width,laws,key = case
    rng = Random(key+OFFSET+1)
    old = {(n,tuple(b)) for k in (key,key+76173281) for n,_,b in trials(k)}
    used = set()
    stats = Counter()
    seen = Counter()
    q = design["question"]
    for name,env,buttons in trials(key+OFFSET):
        draw = (name,tuple(buttons))
        stats.update(draws=1,old=int(draw in old),repeat=int(draw in used))
        fresh = draw not in old and draw not in used
        used.add(draw)
        m,_ = env
        for word in product(range(3),repeat=width):
            setting = [buttons[i] for i in word]
            signal = [value(w,setting,m) for w in laws]
            for t,w in enumerate(laws):
                goal = 2 if signal[0]==signal[1] else t
                obs = [signal[t] if a is None else value(w,inst(width,a,signal,env),m)
                       for a in design["moves"]]
                labels = dict(zip(sorted(set(obs)),rng.sample(range(20000),len(set(obs)))))
                record = [labels[x] for x in obs]
                assert pattern(record)==pattern(obs)
                result = design["decoder"][pattern(record)]
                stats.update(trials=1,cost=len(obs),novel=int(fresh),
                             wrong=int(result is not None and result!=q[goal]),
                             undecoded=int(result is None))
                seen[goal] += 1
    return dict(stats=dict(stats),goal_counts=[seen[i] for i in range(3)],bound=evidence(case))


def run(mode):
    assert sha256((HERE/"policy77.holo").read_bytes()).hexdigest()==KEY
    assert sha256((HERE.parent/"discovering_the_reset"/"plans76.holo").read_bytes()).hexdigest()==PARENT
    data = open_all()[1]["proposals"]
    jobs = [[len(x["menu"][0]),x["laws"]] for x in data]
    rule = packets()[0]["fit"]["program"]
    inputs = {k:sha256((HERE/k).read_bytes()).hexdigest() for k in
              ("design77.py","ask77.py","return.md","return77.py","waves77.py")}
    submitted = json.loads(check_output([sys.executable,"-IB",str(HERE/"design77.py")],
                                        input=json.dumps([rule,jobs]),text=True))
    sealed,h = freeze("return_questions77.json",dict(policy=KEY,parent=PARENT,offset=OFFSET,
                      inputs=inputs,**submitted),mode)
    print("questions",h,"distinct relations",sealed["distinct"],flush=True)
    rows = []
    combined = {}
    for i,(case,design,old) in enumerate(zip(sources(761409),sealed["plans"],data,strict=True)):
        assert case[2]==old["laws"]
        result = exercise(case,design)
        result.update(index=i,kind=case[0],refused=old["options"][0]["program"] is None)
        rows.append(result)
        k = (result["refused"],tuple(design["question"]))
        if k not in combined:
            combined[k] = Counter()
            print("example",i,k,design,result["bound"])
        d = combined[k]
        d.update(result["stats"])
        d.update(cases=1,upper=result["bound"]["cap"],won=design["won"],
                 attained=int(result["bound"]["cap"]==design["won"]),tested=design["tested"],
                 read=len(design["moves"]),edits=design["edits"])
    _,r = freeze("return_scores77.json",dict(parent=h,rows=rows),mode)
    for k,v in combined.items():
        print(k,dict(v))
    print("readback",r)


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
