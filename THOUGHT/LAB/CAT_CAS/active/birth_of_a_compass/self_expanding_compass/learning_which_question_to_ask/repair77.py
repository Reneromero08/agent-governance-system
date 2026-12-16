"""Audit learned tie-breaking separately from objective discovery.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B repair77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from collections import Counter,defaultdict
from hashlib import sha256
from subprocess import check_output
import json
import sys
import numpy as np
from return77 import HERE,freeze,open_all,sources,exercise
from world76 import symmetric,signed

KEY = "9aaa868bb8a7a5e71a369fa2da26ee9fc583eb19438dffb43fd8b263cf89a1b8"


def cyclic(width,law,moves):
    # Independent post-test. Compare the free words for the two
    # settings, cancelling end to beginning as well as adjacent pairs.
    def expand(arm):
        return [v for port in law for i,v in arm if i==port]
    a,b = moves
    if a is None or b is None:
        return None
    u,v = expand(a),expand(b)
    word = []
    for x in [-j for j in reversed(u)]+v:
        if word and word[-1]==-x:
            word.pop()
        else:
            word.append(x)
    while word and word[0]==-word[-1]:
        word = word[1:-1]
    return word


def certificate(width,laws,plan):
    q = plan["question"]
    if q[0]!=q[1] or plan["decoder"]!=[q[2],q[0]]:
        return False
    for w in laws:
        r = cyclic(width,w,plan["moves"])
        if not r or len(r)!=2 or r[0]*r[1]!=-2:
            return False
    return True


def exhaust(width,laws,plan,env):
    table,inv = env
    n = len(inv)
    m = np.asarray(table,dtype=np.int16)
    inverse = np.asarray(inv,dtype=np.int16)
    s = np.arange(n,dtype=np.int16)
    p,q = s[:,None],s[None,:]
    signals = (0,p,q,inverse[q],inverse[p])
    goal = plan["question"]
    by = []
    for t,law in enumerate(laws):
        def run(arm):
            if arm is None:
                return signals[1+t]
            u = [0]*width
            for i,j in arm:
                u[i] = m[u[i],signals[j]]
            y = 0
            for port in law:
                y = m[y,u[port]]
            return y
        a,b = (run(arm) for arm in plan["moves"])
        result = np.where(a==b,*plan["decoder"])
        wrong = result!=np.where(p==q,goal[2],goal[t])
        by.append(int(wrong.sum()))
    return by


def run(mode):
    raw = (HERE/"return_questions77.json").read_bytes()
    assert sha256(raw).hexdigest()==KEY
    designs = json.loads(raw)["plans"]
    old = open_all()[1]["proposals"]
    indices = [i for i,p in enumerate(designs) if len(p["moves"])==2]
    jobs = [[len(old[i]["menu"][0]),old[i]["laws"],designs[i]] for i in indices]
    source = HERE/"select77.py"
    selected = json.loads(check_output([sys.executable,"-IB",str(source)],text=True,
                                        input=json.dumps(jobs)))
    pins = {k:sha256((HERE/k).read_bytes()).hexdigest()
            for k in ("repair.md","select77.py","repair77.py","return77.py","ask77.py")}
    locked,h = freeze("repair_questions77.json",dict(inputs=pins,parent=KEY,indices=indices,
                      **selected),mode)
    print(h,locked["folds"])
    print("ties",[len(x["records"]) for x in locked["data"]])
    cases = list(sources(761409))
    envs = [symmetric(4),signed()]
    stats = defaultdict(Counter)
    rows = []
    for i,x in zip(indices,locked["data"],strict=True):
        case = cases[i]
        _,width,laws,_ = case
        assert laws==old[i]["laws"]
        scores = {}
        for method,id in x["picks"].items():
            if id not in scores:
                p = x["records"][id]
                plan = {**designs[i],"moves":p["moves"],"decoder":p["decoder"]}
                assert len(p["moves"])==2 and sum(map(lambda a:len(a or ()),p["moves"]))==plan["edits"]
                replay = exercise(case,plan)
                row = dict(error3=p["error"],replay=replay["stats"]["wrong"],
                           certificate=certificate(width,laws,plan),
                           differences=[cyclic(width,w,p["moves"]) for w in laws],
                           all4=exhaust(width,laws,plan,envs[0]),
                           all_signed=exhaust(width,laws,plan,envs[1]))
                scores[id] = row
            r = scores[id]
            stats[method].update(cases=1,certified=r["certificate"],error3=r["error3"],
                                 replay=r["replay"],all4=sum(r["all4"]),all_signed=sum(r["all_signed"]))
        rows.append(dict(index=i,scores=scores))
    _,r = freeze("repair_scores77.json",dict(parent=h,rows=rows),mode)
    print("readback",r)
    for name,v in stats.items():
        print(name,dict(v))


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
