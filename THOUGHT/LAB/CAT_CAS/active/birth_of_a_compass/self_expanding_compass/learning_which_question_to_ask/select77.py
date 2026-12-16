"""Compare equally priced realizations of an already learned question.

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
from pathlib import Path
from itertools import combinations,permutations,product
import sys
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(1,str(HERE.parent/"discovering_the_reset"))
from reader76 import catalogue,games,matches,row,responses
from ask77 import answer

CRITERIA = ("first","last","long","short","balanced")


def sym3():
    group = list(permutations(range(3)))
    m = [[group.index(tuple(a[j] for j in b)) for b in group] for a in group]
    return m,[t.index(0) for t in m]


def errors(words,decoder,question):
    m,inv = sym3()
    wrong = 0
    for x,y,t in product(range(len(m)),range(len(m)),range(2)):
        sig = (0,x,y,inv[y],inv[x])
        def read(w):
            z = 0
            for i in w:
                z = m[z][sig[i]]
            return z
        observed = int(read(words[0][t])!=read(words[1][t]))
        wrong += int(decoder[observed]!=question[2 if x==y else t])
    return wrong


def ties(width,laws,plan):
    truth,encode,first = games((2,3,5,7))
    full = sum(truth)
    opts = [(None,first,((1,),(2,)))]
    for effect,edits in catalogue(width,laws,3).items():
        opts.append((edits,encode(effect),responses(laws,row(width,edits))))
    q = plan["question"]
    records = []
    for (a,u,w),(b,v,z) in combinations(opts,2):
        edits = [len(a or ()),len(b or ())]
        if sum(edits)!=plan["edits"]:
            continue
        good = matches(u,v,full)
        decoder = [answer(q,[i for i,m in enumerate(truth) if m&s]) for s in (good,full^good)]
        if None in decoder:
            continue
        length = sum(len(r) for r in w+z)
        records.append(dict(moves=[a,b],decoder=decoder,length=length,edits=edits,
                            error=errors((w,z),decoder,q)))
    assert json.loads(json.dumps(records[0]["moves"]))==plan["moves"]
    assert records[0]["decoder"]==plan["decoder"]
    lo = lambda key:min(range(len(records)),key=lambda i:key(records[i]))
    picks = dict(first=0,last=len(records)-1,long=lo(lambda x:-x["length"]),
                 short=lo(lambda x:x["length"]),balanced=lo(lambda x:max(x["edits"])),
                 sym3=lo(lambda x:x["error"]))
    return dict(records=records,picks=picks)


def select(jobs):
    data = [ties(*entry) for entry in jobs]
    folds = []
    for start in range(0,len(data),4):
        train = [x for i,x in enumerate(data) if not start<=i<start+4]
        risk = {c:sum(x["records"][x["picks"][c]]["error"] for x in train) for c in CRITERIA}
        best = [c for c in CRITERIA if risk[c]==min(risk.values())]
        folds.append(dict(start=start,risk=risk,best=best))
        for x in data[start:start+4]:
            x["picks"]["learned"] = x["picks"][best[0]]
    return dict(folds=folds,data=data)


if __name__=="__main__":
    print(json.dumps(select(json.load(sys.stdin))))
