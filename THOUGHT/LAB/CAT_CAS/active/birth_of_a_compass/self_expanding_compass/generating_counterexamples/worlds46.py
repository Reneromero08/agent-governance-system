"""Self-supervise a ranking change with competing completions from paid histories.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run46.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test forgetting using the worlds an incomplete rule can generate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import json
import sys
from collections import Counter
from random import Random
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rivals46 import candidates, audit, choose, check, project
from fork45 import recall


def gardens(logs,memory,meter):
    # Length no greater than 56 is the inherited representability constraint.
    # Only an incomplete parent clock can supply distinct completions.
    for i,xs in enumerate(logs):
        parent,expense = recall(xs,*memory)
        meter["recover"] += expense
        if not parent or not parent["fork"] or 2*len(parent["cycle"])>56:
            continue
        a,b,_ = parent["fork"]
        for u in (a,b):
            for v in (a,b):
                child = u+[x*parent["p"] for x in v]
                yield i,child,u!=v


def quiz(pool,future,synthetic):
    # A later nonblank quiz reading can fill a gap but must never contradict
    # the candidate. Score one such quiz per candidate before doing selection.
    scores = []
    for item in pool:
        state = item["cycle"].copy()
        right = wrong = 0
        for t,x in enumerate(future):
            if not x:
                continue
            q,j = divmod(t,len(state))
            y = x*item["p"]**q
            if state[j]:
                right += state[j]==y
                wrong += state[j]!=y
            state[j] = y if not state[j] else state[j]
        scores.append((int(not wrong and (not synthetic or 0 not in state) and right>0),
                       int(wrong>0),right,wrong))
    return scores


def learn(logs,memory):
    check(len(logs)==51 and all(len(z)==639 for z in logs))
    meter = Counter()
    rng = Random(4612)
    cases = []
    def add(xs,truth,kind):
        pool,expense = candidates(xs,*memory)
        info = [audit(xs,r) for r in pool]
        meter["rank_preparation"] += expense+sum(4*r["start"]+len(r["cycle"])+4 for r in pool)
        meter["candidate_quiz_ticks"] += len(pool)*len(truth)
        meter[kind] += 1
        if len(pool)>1:
            meter[kind+"_ambiguous"] += 1
        cases.append((info,quiz(pool,truth,kind!="history"),kind))
    for xs in logs:
        add(xs[:416],xs[416:],"history")
    garden = list(gardens(logs,memory,meter))
    for i,child,distinct in garden:
        for mask in logs:
            # Simulated retention uses historical mask patterns. No solver
            # or knowledge of the real reason for a blank is used.
            k = rng.randrange(len(child))
            src = rng.randrange(224)
            pattern = [child[(k+t)%len(child)] for t in range(544)]
            prefix = [x if flag else 0 for x,flag in zip(pattern[:416],mask[src:src+416],strict=True)]
            add(prefix,pattern[416:],"braid" if distinct else "repeat")
            old = pattern.copy()
            # A distinct past might be an obsolete regime. Punish indiscriminate
            # rejection of a candidate just because that past disagrees.
            cut = rng.randrange(48,209)
            for t in range(cut):
                old[t] = rng.choice((-1,1))
            add([x if flag else 0 for x,flag in zip(old[:416],mask[src:src+416],strict=True)],
                pattern[416:],"changed")
            meter["simulated_ticks"] += 2*len(pattern)

    def score(program):
        detail = {k:Counter() for k in ("history","braid","repeat","changed")}
        for info,marks,kind in cases:
            decision = choose(info,program)
            meter["score_entries"] += len(info)
            if decision is None:
                detail[kind]["abstain"] += 1
                continue
            good,bad,right,wrong = marks[decision]
            detail[kind].update(good=good,bad=bad,right=right,wrong=wrong,utility=good-4*bad)
        return dict(program=program,detail=detail,total=sum(c["utility"] for c in detail.values()),
                    practice=detail["history"]["utility"])
    trials = [score(("none",0)),score(("hard",0))]
    for key in ("contradictions","retired","holes","age"):
        for k in range(7):
            trials.append(score((key,1<<k)))
    # First wins ties. With no strict gain, keep the inherited ranking.
    return dict(winner=max(trials,key=lambda z:z["total"])["program"],
                practice=max(trials,key=lambda z:z["practice"])["program"],
                parents=sorted(set(i for i,_,_ in garden)),trials=trials,work=meter)


if __name__=="__main__":
    print(json.dumps(learn(*json.load(sys.stdin))))
