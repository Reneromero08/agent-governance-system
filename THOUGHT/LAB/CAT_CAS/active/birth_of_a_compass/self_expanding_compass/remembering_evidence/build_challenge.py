"""Search only from rival predictions, then validate proposed interventions on tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, retain a learned family and seek a decisive earlier or constructed trial
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
from itertools import combinations
from random import Random

from prior_menus import (PARENT,OLDER,archive,check,confirm,earlier,features,ident,
                         initial,inspect,proposals,reconstructed,start,update)
from remember_policy import KIND,classes,cli,reopen,save,seal,write_family
from measure_value import observe_trial
from ceiling import analyze
from bound_value import counts,decisions


def old_limit(worlds,state):
    # A support fixes all single and pair maxima. The first maximal
    # single is the only order choice affecting the adaptive outcome.
    rules = [row for row in range(len(archive()["second"])) if state[1]>>row&1]
    from evidence_value import syntax
    forms = [syntax(archive()["second"][j]) for j in rules]
    for a,op,b,rev in forms:
        check(a==("unsplit",[0,1,-1]) and b[0]=="pair" and b[1] in ([0,1,-1],[0,1,1]),
              "Unexpected formula for subset test")
    total = Counter()
    disagreements = []
    for k,w in enumerate(worlds):
        base,single,double = counts(w)
        n = len(single)
        check(all(sum(g==j for g,y in set(w.roles))==4 for j in set(g for g,y in w.roles)),
              "Binary shortcut inapplicable")
        # Include physically repeated columns. One input alone and any
        # number of copies of it are insufficient for four labels.
        pairs = dict(zip(combinations(range(n),2),double,strict=True))
        ref = analyze(w)
        for size in range(2,n+1):
            for ids in combinations(range(n),size):
                detail = base,[single[i] for i in ids],[pairs[x] for x in combinations(ids,2)]
                _,votes = decisions(detail,{},forms)
                total["supports"] += 1
                if len(set(votes.values()))<2:
                    continue
                total["split"] += 1
                outcomes = []
                for first in ids:
                    order = (first,)+tuple(j for j in ids if j!=first)
                    _,won,_ = ref(order)
                    outcomes.append(won)
                    total["first_positions"] += 1
                    total["decisive"] += int(sum(won)==1)
                disagreements.append([k,ids,outcomes])
    return dict(totals=total,examples=disagreements)


def order_candidates(kind,old):
    (rank,live,growth),state,worlds,_ = start()
    view = (1,state[1]) if live else (0,initial()[0])
    jobs,inspections = [],0
    for action,world,repeats in proposals(kind,old):
        ob = inspect(world)
        yes = (ob.extra&state[1]).bit_count()
        minority = min(yes,state[1].bit_count()-yes)
        x = features(ob,view)
        key = (minority,)+tuple(s*x[k] for k,s in rank)
        inspections += 1
        for shift in range(repeats):
            item = action if not shift else (*action[:-1],shift)
            jobs.append((key,item))
    rng = Random(838271000+int(kind=="product"))
    control = rng.sample(jobs,min(8,len(jobs)))
    jobs.sort(key=lambda r:r[0],reverse=True)
    return jobs,control,dict(options=len(jobs),scored=inspections,
                             disagreement=sum(int(k[0]>0) for k,_ in jobs),
                             order=ident(jobs))


def try_candidates(kind,old,offers):
    _,state,worlds,_ = start()
    log = []
    for key,action in offers[:8]:
        if len(classes(state[1]))==1:
            break
        w = reconstructed(kind,action,old)
        ob = inspect(w)
        recipe = None
        if kind=="product":
            k,i,j,r = action
            recipe = confirm(worlds[k],i,j)
        result = observe_trial(w,PARENT)
        after = update(state,ob,result["won"])
        check(after[1]>0,"All alternatives exhausted")
        log.append(dict(action=action,key=key,compiled=recipe,evidence=result,
                        before=state[1],after=after[1]))
        state = after
    return dict(history=log,left=state[1],classes=sorted(classes(state[1])))


def learn(write):
    policy,state,worlds,trace = start()
    old = earlier()
    limit = old_limit(worlds,state)
    print("Rewiring",limit["totals"],flush=True)
    results = {}
    for kind in ("recall","product"):
        pool = old if kind=="recall" else []
        ranked,random,bill = order_candidates(kind,pool)
        chosen = try_candidates(kind,pool,ranked)
        control = try_candidates(kind,pool,random)
        results[kind] = dict(bill=bill,selected=chosen,random=control)
        print(kind,bill,"selected",chosen["left"],"random",control["left"],
              [(t["action"],t["evidence"]["won"]) for t in chosen["history"]],flush=True)
    # The main reader consults recall first. The product search is a
    # separate intervention with catalogue retrieval withheld.
    recalled = results["recall"]["selected"]
    candidate = recalled if len(recalled["classes"])==1 else results["product"]["selected"]
    chosen = candidate["left"]
    if len(recalled["classes"])>1:
        chosen &= recalled["left"]
    weights,fit = write_family(chosen)
    body = dict(parent=(OLDER/"learning.holo").read_text(),state=chosen,weights=weights,
                native=ident(weights),fit=fit,trace=trace,sources=[(p,ident(vars(w))) for p,w in old],
                limit=limit,results=results,prior=state,policy=policy)
    pin = save("family.holo",seal(KIND,body),write)
    check(reopen(pin)[1]==(0,chosen),"Native recovery failed")


if __name__=="__main__":
    learn(*cli(0))
