"""Preserve the tied comparisons, then ask about substitutions the reader makes on its own examples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
from collections import Counter
from random import Random
import sys

from inputs import HERE,PARENT,HYPOTHESES,student,check,batch,changes,marking,summary
from committee import predict
from learn import inspect
from inherit import digest,ident,old,envelope,open_record,transition

KIND = "compass.substitution_study.v1"


def save(name,raw,write):
    path = HERE/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,digest(raw),flush=True)
    return digest(raw)


def package(kind,data,label):
    return envelope(kind,data,[transition({},data,label,0)],"preserve the unresolved equivalence classes")


def materialize(tied,program,code):
    rows = []
    for case,g in enumerate(batch(0)+batch(1)):
        ref = marking(g,program,code)
        check(inspect(g,ref)[0]=="closed","Damaged development reference")
        key = {i:summary(g,ref,HYPOTHESES[i]) for i in tied}
        for positions,alternative in changes(ref):
            yes = frozenset(i for i in tied if summary(g,alternative,HYPOTHESES[i])==key[i])
            rows.append((case,positions,g,alternative,yes))
    return rows


def select(rows,tied,policy,limit=None,seed=0):
    live = set(tied)
    history = []
    available = list(range(len(rows)))
    if policy=="shuffle":
        Random(seed).shuffle(available)
    while live and (limit is None or len(history)<limit):
        if policy=="split":
            def guaranteed(index):
                n = len(rows[index][-1]&live)
                return min(n,len(live)-n)
            pick = max(available,key=guaranteed)
            if guaranteed(pick)==0:
                break
        elif policy=="first_split":
            pick = next((j for j in available if 0<len(rows[j][-1]&live)<len(live)),None)
            if pick is None:
                break
        else:
            pick = available[len(history)]
        case,pos,g,alternative,yes = rows[pick]
        # Only this point accesses the physical veto on an alternative.
        ok = inspect(g,alternative)[0]=="closed"
        before = sorted(live)
        live = live&yes if ok else live-yes
        history.append(dict(case=case,flips=list(pos),query=pick,yes=sorted(yes),observed=ok,
                            before=before,after=sorted(live)))
    return dict(history=history,live=sorted(live))


def gather():
    weights,_ = student.reopen(PARENT)
    before,programs,_,failed,_ = student.parent()
    codes = old.decode(weights)
    check(old.decode(before)==codes,"Changed search")
    historical = predict(programs,failed,codes[-1],False)
    tied = [j for j,err in enumerate(historical["candidates"]) if err==historical["errors"]]
    check(len(tied)==17 and historical["errors"]==0,"Failed to reproduce tie")
    rows = materialize(tied,programs[-1],codes[-1])
    answer = select(rows,tied,"split")
    budget = len(answer["history"])
    orders = [list(reversed(tied))]
    for seed in range(32):
        orders.append(Random(90228+seed).sample(tied,len(tied)))
    check(all(select(rows,order,"split")==answer for order in orders),"Order dependence")
    arms = {p:select(rows,tied,p,budget) for p in ("first","first_split")}
    shuffled = [select(rows,tied,"shuffle",budget,79923+i)
                for i in range(64)]
    signature = ident([[i,list(p),sorted(y)] for i,p,_,_,y in rows])
    print("tied",tied,"queries",len(rows),"asked",budget,"left",answer["live"],
          "controls",{k:len(v["live"]) for k,v in arms.items()},
          "random",Counter(len(x["live"]) for x in shuffled),flush=True)
    return dict(parent=PARENT,original=historical,tied=tied,study=answer,controls=arms,
                shuffled=shuffled,reordered=len(orders),signature=signature,universe=len(rows),
                sources={k:digest((HERE/k).read_bytes()) for k in ("PROTOCOL.md","inputs.py","intervene.py")})


def main(mode):
    check(mode in ("check","record"),"Bad mode")
    body = gather()
    raw = package(KIND,body,"choose_counterfactual_substitutions")
    check(ident(open_record(raw,digest(raw),KIND))==ident(body),"Unstable packet")
    save("substitutions.holo",raw,mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
