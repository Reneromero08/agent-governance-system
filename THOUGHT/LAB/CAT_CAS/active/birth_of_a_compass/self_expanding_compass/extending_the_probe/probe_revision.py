"""Diagnose residual equivalence classes and decide when a previously tied policy merits a second edit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
"""
from functools import lru_cache
from itertools import combinations,product
from pathlib import Path

from repair_question import Effects,check,score_first
from probe_memory import STRATEGIES,decode as decode_parent,ident,reopen
from learn_probes import predict

ROOT = Path(__file__).resolve().parent
PARENT = "3b418e96f7cc32126c9d3ff268974fd22d357435e8532bb2a61bc159b305b512"
STYLES = ("quadratic","extend","restart","constant")
POLICIES = list(product(range(6),STYLES))


@lru_cache(None)
def prior():
    return reopen(PARENT)


def eligible():
    body,program = prior()
    rule = STRATEGIES[program[0]]
    orders = {STRATEGIES[j][3] for j in body["ties"] if STRATEGIES[j][:3]==rule[:3]}
    check(rule[:3]==(2,0,0) and rule[3] in orders,"Unexpected operator library")
    return [j for j,(ordering,style) in enumerate(POLICIES) if ordering in orders]


def incumbent():
    return POLICIES.index((STRATEGIES[prior()[1][0]][3],"quadratic"))


def model(r):
    expr = prior()[1][2]
    return Effects(r,predict(r,expr))


def construct(agent,policy):
    ordering,style = POLICIES[policy]
    head = agent.repair(list(range(agent.n)),2,"extend",ordering)[0]
    return score_first(agent,head,2 if style=="quadratic" else 3,style)


def obstruction(agent,graph):
    # Find two live translations with different cost functions.
    # Singleton and pair bills determine the weighted matching.
    for branch in graph["groups"]:
        for value,live in branch["cells"]:
            if len(live)<=agent.tie:
                continue
            u = live[0]
            def matching(s):
                return {tuple(sorted((x^s,y^s))) for x,y in agent.edges}
            a = matching(u)
            for v in live[1:]:
                b = matching(v)
                if a==b:
                    continue
                for subset in ((j,) for j in range(agent.n)):
                    i, = subset
                    p = int(any(i in e for e in a))
                    q = int(any(i in e for e in b))
                    if p!=q:
                        break
                else:
                    subset = min(a^b)
                    p,q = [sum((i in subset)^(j in subset) for i,j in z) for z in (a,b)]
                check(p!=q,"Missing witness")
                return dict(origins=[u,v],bills=[branch["bill"],value],test=subset,
                            differing_counts=[p,q],family=live)
    return None


def size(agent):
    return [agent.compared,agent.rows,agent.filtered,agent.created]


def choose(r,current,candidates):
    agent = model(r)
    base = construct(agent,current)
    failure = obstruction(agent,base)
    check(bool(failure)==bool(base["rank"][0]),"Incomplete diagnosis")
    trials = []
    surviving = candidates
    choice = current
    if failure:
        for j in candidates:
            graph = construct(agent,j)
            trials.append(dict(id=j,rank=graph["rank"],fingerprint=ident(graph)))
        surviving = [row["id"] for row in trials if not row["rank"][0]]
        if surviving:
            choice = min(trials,key=lambda row:(row["rank"],row["id"]))["id"]
    chosen = construct(agent,choice)
    return dict(rank=r,previous=current,baseline=base["rank"],witness=failure,
                old_tree=ident(base),trials=trials,surviving=surviving,accepted=current!=choice,
                chosen=choice,policy=POLICIES[choice],evidence=chosen,work=size(agent))


def repeat(r,j):
    graph = construct(model(r),j)
    check(graph["rank"][0]==0,"Prior task regressed")
    return ident(graph)
