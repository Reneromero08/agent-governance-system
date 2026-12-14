"""Learn a disagreement statistic from prior successful repairs, then generate teaching cases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use previous corrections to predict what disagreement will expose an inadequate reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite directed record families with a supplied physical veto in software
"""
from collections import Counter,defaultdict
from itertools import product
from random import Random
import sys

from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from choosing_a_counterexample.worlds import ROOT,PREVIOUS,batch,development
from objects import check,cost,represent,search,symbols
from learn import decode,inspect
import access
from inherit import digest,envelope,ident,old,open_record,transition

PARENT = "43359dbe0160220cc7cbb247df83e428a2b4c772d8c62a9fe5060c7343d55d19"
FAMILY = "compass.disagreement_study.v1"
HYPOTHESES = list(product(((1,0),(0,1),(1,1),(1,-1)),("all","inner","outer"),
                          ("sum","nonzero","sorted","ordered")))


def save(name,raw,write):
    path = ROOT/name
    if write and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,digest(raw),flush=True)
    return digest(raw)


def parent():
    w,programs,view = access.reopen(1,PARENT)
    data = open_record((PREVIOUS/"occurrences.holo").read_bytes(),PARENT,access.KIND)["data"]
    table = [(j,m) for j,bits in data["learned"]["version_space"]
             for m in range(1024) if int(bits,16)>>m&1]
    return w,[tuple(x) for x in programs],view,data["learned"]["failed"],table


def rank_key(program):
    i,m = program
    return (*cost(i),m.bit_count(),i,m)


def proposals(g,live,code):
    # Only inherited search outputs enter selection. No veto yet.
    charts = {}
    arms = defaultdict(list)
    work = Counter()
    for i,mask in live:
        if i not in charts:
            view = represent(g,i)
            route,calls,_ = search(view[0],code)
            charts[i] = symbols(view,route)
            work.update(searches=1,attempts=1+calls,pairs=sum(map(len,view[0])))
        tags = charts[i]
        flags = decode(tags,mask)
        arms[flags].append((i,mask))
    return arms,work


def summary(g,marks,h):
    if h=="raw":
        return marks
    (x,y),region,kind = h
    n,arcs = g
    vector = [0]*n
    for (a,b),flag in zip(arcs,marks,strict=True):
        if flag:
            vector[a] += x
            vector[b] += y
    if region=="inner":
        vector = vector[1:-1]
    elif region=="outer":
        vector = [vector[0],vector[-1]]
    if kind=="sum":
        return sum(vector)
    if kind=="nonzero":
        return sum(v!=0 for v in vector)
    if kind=="sorted":
        vector.sort()
    return tuple(vector)


def predict(programs,failed,code,shuffle):
    examples = batch(0)+batch(1)
    errors = {len(batch(0))+x["case"] for x in failed}
    labels = [i in errors for i in range(len(examples))]
    if shuffle:
        Random(692836).shuffle(labels)
    scores = [0]*len(HYPOTHESES)
    work = Counter()
    for g,target in zip(examples,labels,strict=True):
        options,spent = proposals(g,programs,code)
        work.update(spent)
        for k,h in enumerate(HYPOTHESES):
            different = len({summary(g,marks,h) for marks in options})>1
            scores[k] += int(different!=target)
    best = min(range(len(scores)),key=lambda k:(
        scores[k],sum(t!=0 for t in HYPOTHESES[k][0]),k))
    return dict(selected=HYPOTHESES[best],errors=scores[best],candidates=scores,
                history=len(examples),positive=len(errors),cost=dict(work))


def select(table,code,h,budget=None):
    live = table
    requests = []
    work = Counter()
    for i,g in enumerate(development()):
        if budget is not None and len(requests)>=budget:
            break
        arms,spent = proposals(g,live,code)
        work.update(spent)
        work.update(scanned=1,markings=len(arms))
        if h!="passive" and len({summary(g,f,h) for f in arms})<2:
            continue
        retain = set()
        responses = []
        for flags,programs in arms.items():
            status,where = inspect(g,flags)
            work.update(vetoes=1)
            if status=="closed":
                retain.update(programs)
            responses.append(dict(marks=flags,status=status,where=where,programs=programs))
        live = [t for t in live if t in retain]
        requests.append(dict(index=i,input=g,responses=responses,remaining=len(live)))
        if not live:
            break
    return dict(statistic=h,requests=requests,live=live,work=dict(work),
                choice=min(live,key=rank_key) if live else None)


def seal(body):
    return envelope(FAMILY,body,[transition({},body,"ask_about_disagreements",0)],
                    "preserve every interpretation until an explicit veto")


def main(mode):
    check(mode in ("check","record"),"Bad command")
    weights,programs,_,failed,table = parent()
    code = old.decode(weights)[-1]
    check(min(table,key=rank_key)==programs[-1],"Wrong incumbent")
    model = predict(programs,failed,code,False)
    shuffled = predict(programs,failed,code,True)
    print("predictors",model["selected"],model["errors"],shuffled["selected"],shuffled["errors"])
    learned = select(table,code,model["selected"])
    budget = len(learned["requests"])
    arms = dict(learned=learned)
    for name,h in (("passive","passive"),("raw","raw"),("shuffled",shuffled["selected"])):
        arms[name] = select(table,code,h,budget)
    for label,arm in arms.items():
        print(label,len(arm["requests"]),len(arm["live"]),arm["choice"],arm["work"],flush=True)
    body = dict(parent=PARENT,search=code,previous=programs,table=table,model=model,
                shuffled=shuffled,arms=arms,sources={f:digest((ROOT/f).read_bytes())
                for f in ("PROTOCOL.md","worlds.py","committee.py")})
    raw = seal(body)
    check(seal(open_record(raw,digest(raw),FAMILY))==raw,"Changed committee")
    save("committee.holo",raw,mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
