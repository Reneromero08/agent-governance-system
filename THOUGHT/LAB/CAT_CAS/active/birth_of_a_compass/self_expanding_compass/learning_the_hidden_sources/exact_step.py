"""Recompute one predictive decision with integer numerators on the learned demonstration model.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from math import lcm

from apparatus import HERE,open_record,check
from observe_results import LEARNING
from induction import Filter


def witness():
    study = open_record((HERE/"learning.holo").read_bytes(),LEARNING,"compass.learn_source_rule.v1")["study"]
    idx = study["first"]
    r = study["examples"][idx]
    model = r["models"][study["chosen"][idx]]["model"]
    E,Q = model["e"],model["q"]
    k,span = len(E),6*model["w"]
    unit = lcm(*map(sum,Q))
    # Uniform prior, one observation. Use one common denominator
    # for the two joint vectors and all candidate continuations.
    den = k*63*unit*span
    base = [unit*(span-1)+unit for _ in Q]
    choices = []
    for action in range(6):
        branches = []
        for hit in (1,0):
            joint = [0]*k
            for s,row in enumerate(Q):
                likelihood = E[s][action] if hit else 63-E[s][action]
                for j,x in enumerate(row):
                    joint[j] += likelihood*((span-1)*unit*int(s==j)+x*(unit//sum(row)))
            values = [sum(joint[j]*E[j][a] for j in range(k)) for a in range(6)]
            branches.append(dict(joint=joint,scores=values))
        yes,no = branches
        check(sum(yes["joint"])+sum(no["joint"])==den and
              sum(yes["joint"])==sum(base[i]*E[i][action] for i in range(k)),
              "Non-conservative update")
        fixed = max(a+b for a,b in zip(yes["scores"],no["scores"],strict=True))
        continuation = max(yes["scores"])+max(no["scores"])
        check(continuation>=fixed,"Lower branch optimum")
        choices.append(dict(action=action,continuation=continuation,fixed=fixed,
                            value=63*sum(yes["joint"])+continuation,hit=yes,miss=no))
    selected = max(choices,key=lambda z:z["value"])
    check(Filter(model).act()[0]==selected["action"],"Inexact greedy lookup")
    return dict(mass=den,total=63*den,choices=choices,selected=selected)
