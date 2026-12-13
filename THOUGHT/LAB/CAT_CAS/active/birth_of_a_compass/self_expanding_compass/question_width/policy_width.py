"""Diagnose the old menu and choose when to stop growing an intervention.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
import numpy as np

from width_source import (LAWS,baseline,check,ident,inputs,parent,reconstruct,scaled,start)
from project_signs import PROGRAMS,generate,table,words_for
from switch_width import confirm,prepare
from sign_functions import compile_table,groups
from rank_signs import predict
from revision import Revised
from remember_policy import classes
from prior_menus import inspect,update
from measure_value import observe_trial

ARMS = ("learned","parent","blind","scratch","unranked","simple","old_votes")


def frozen(w,seed):
    sigs = words_for(w)
    chosen,active = parent()[1]
    pool = Revised(w,seed,active)
    available = pool.family(chosen)
    top = pool.take(available)
    action = top["action"]
    z = compile_table(w,action)
    q = table(sigs,action[2:],inputs(z)[0].tolist())
    check(prepare(w,q)==z,"Lost inherited operation")
    return dict(question=q,score=top["votes"],width=3,action=action,
                work=dict(ranked=len(available),considered=pool.bill["offers"],
                          visited=120,attempted=len(available),exhausted=True,truncated=0))


def choose(w,seed,rule,index,arm="learned"):
    if arm=="parent":
        return frozen(w,seed)
    order,kind = PROGRAMS[index]
    blind = arm in ("blind","scratch")
    if arm=="scratch":
        order = "shuffled"
    threshold = rule["threshold"] if kind=="inferred" else 1
    if arm in ("simple","scratch","unranked"):
        threshold = 1
    active = baseline()[1] if arm=="old_votes" else parent()[1][1]
    offset = 0
    accepted = None
    peak = 0
    def stop(batch):
        nonlocal accepted,offset,peak
        if arm in ("scratch","unranked"):
            scores = np.ones(len(batch),dtype=int)
        else:
            cols = np.frombuffer(b"".join(x[1] for x in batch),dtype=np.uint8).reshape(len(batch),-1)
            votes,gap = predict(w,cols,active)
            scores = gap if arm=="simple" else votes
        peak = max(peak,int(scores.max()))
        hits = np.flatnonzero(scores>=threshold)
        if len(hits):
            accepted = offset+int(hits[0]),int(scores[hits[0]])
        offset += len(batch)
        return accepted is not None
    words,candidate,stats,trace = generate(w,seed,rule["laws"],order,blind,stop)
    check(offset==len(candidate),"Unscored candidate")
    q = None
    status = "exhausted" if stats["exhausted"] else "budget"
    score,width = 0,0
    if accepted is not None:
        ix,score = accepted
        subset,col = candidate[ix]
        width = len(subset)
        q = table(words,subset,col)
        status = "selected"
    return dict(question=q,score=score,width=width,peak=peak,status=status,work=stats,
                stop=threshold,first=None if accepted is None else accepted[0])


def trial(w,plan,pin):
    q = plan["question"]
    if q is None:
        return dict(result=None,decisive=0)
    z,compilation = confirm(w,q)
    actual = observe_trial(z,pin)
    after = update(start()[1],inspect(z),actual["won"])
    check(after[1]>0,"No coherent decision")
    return dict(result=actual,compiled=compilation,left=after[1],
                decisive=int(len(classes(after[1]))==1))


def learn(pin):
    prior = reconstruct()
    print("Inferred",[LAWS[i] for i in prior["laws"]],prior["stable"],prior["threshold"],flush=True)
    examples = []
    records = []
    for i in range(8):
        seed = 861000000+i
        w = scaled(seed,4<<(i%2),True)
        p = frozen(w,seed)
        result = trial(w,p,pin)
        records.append(dict(seed=seed,device=ident(vars(w)),inherited=p,receipt=result))
        examples.append(w)
    base = sum(r["receipt"]["decisive"] for r in records)
    trigger = len(records)-base>=2
    standings = []
    if trigger:
        for r,w in zip(records,examples,strict=True):
            r["picks"] = [choose(w,r["seed"],prior,i) for i in range(len(PROGRAMS))]
        for r,w in zip(records,examples,strict=True):
            paid = {}
            for choice in r["picks"]:
                key = ident(choice["question"])
                if key not in paid:
                    paid[key] = trial(w,choice,pin)
            r["receipts"] = paid
        for i in range(len(PROGRAMS)):
            choices = [r["picks"][i] for r in records]
            hits = [r["receipts"][ident(r["picks"][i]["question"])]["decisive"] for r in records]
            units = sum(p["width"]*h for p,h in zip(choices,hits,strict=True))
            standings.append([sum(hits),-units,-sum(p["work"]["ranked"] for p in choices),
                              -sum(p["work"]["attempted"] for p in choices),-i])
    winner = max(range(len(standings)),key=standings.__getitem__) if standings else None
    keep = winner is not None and standings[winner][0]>base
    print("Parent",base,"programs",standings,"winner",winner,"admitted",keep,flush=True)
    return dict(rule=prior,devices=records,trigger=trigger,base=base,standings=standings,
                winner=winner,accepted=keep)
