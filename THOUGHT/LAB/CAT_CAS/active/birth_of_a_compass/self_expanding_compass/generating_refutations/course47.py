"""Use the parent's invented continuations to select how to challenge a forecast.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import json
from pathlib import Path
import sys
from collections import Counter
from random import Random

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rivals47 import (SIZE,SPAN,CAP,TAIL,HORIZON,check,project,select,build,ask)
from worlds46 import gardens


def rehearse(logs,memory,ranking):
    check(len(logs)==51 and all(len(xs)==639 for xs in logs))
    meter = Counter()
    rng = Random(470103)
    lessons = []
    for i,word,distinct in gardens(logs,memory,meter):
        for z in range(3):
            origin = rng.randrange(len(word))
            size = SIZE+SPAN+HORIZON+1
            steady = [word[(t+origin)%len(word)] for t in range(size)]
            mask = logs[rng.randrange(len(logs))]
            for kind in ("stable","shift","surprise"):
                stream = steady.copy()
                if kind=="shift":
                    cut = rng.randrange(40,SIZE//2)
                    stream[:cut] = rng.choices((-1,1),k=cut)
                if kind=="surprise":
                    cut = SIZE+SPAN-rng.randint(8,100)
                    stream[cut:] = rng.choices((-1,1),k=size-cut)
                seed = [s if mask[j] else 0 for j,s in enumerate(stream[:SIZE])]
                chosen,work,_ = select(seed,memory,ranking)
                # Surrogate opportunities, not paired counterfactual labels.
                # Over two re-sampled historical erasures allow the active arm
                # to expose its own sign if either mask is nonblank.
                a,b = rng.sample(logs,2)
                offset = rng.randrange(len(a))
                available = [bool(a[t%len(a)] or b[(t+offset)%len(b)]) for t in range(SPAN)]
                meter.update(recall=work,world_ticks=size,mask_tests=2*SPAN)
                lessons.append((kind,seed,chosen,stream,available))
    return lessons,meter


def play(lessons,code,terms):
    totals = Counter()
    for kind,seed,chosen,world,mask in lessons:
        def read(t,a):
            s = world[SIZE+t]
            return s if mask[t] and 2*a-33==s else 0
        family,expense,_ = build(seed,chosen,code,"target")
        prediction,report = ask(family,code,terms,read)
        totals.update(queries=report["used"],work=expense+sum(report["work"].values())+SPAN)
        if prediction:
            r = dict(p=prediction[0],cycle=prediction[1])
            correct = all(project(r,j)==world[SIZE+SPAN+j] for j in range(1,HORIZON+1))
            outcome = "right" if correct else "wrong"
        else:
            outcome = "skip"
        totals[kind+"_"+outcome] += 1
        totals[outcome] += 1
    return dict(plan=code,score=totals["right"]-4*totals["wrong"],counts=totals)


def train(logs,memory,ranking,terms):
    lessons,meter = rehearse(logs,memory,ranking)
    check(len(lessons)>0)
    trials = {}
    edits = []
    todo = {(0,1,0)}
    while todo:
        next_set = set()
        for code in sorted(todo):
            trial = play(lessons,code,terms)
            trials[code] = trial
            c = trial["counts"]
            meter.update(policy_work=c["work"],simulated_purchases=c["queries"])
            full,cut,watch = code
            if c["wrong"]:
                next_set.update(((1,cut,watch),(full,cut,1)))
            if c["skip"] or c["wrong"]:
                for nxt in range(4):
                    next_set.add((full,nxt,watch))
        edits.append(sorted(todo))
        todo = next_set-trials.keys()
    def rank(trial):
        c = trial["counts"]
        return (-trial["score"],c["wrong"],c["queries"],c["work"],trial["plan"])
    ordered = sorted(trials.values(),key=rank)
    return dict(winner=ordered[0]["plan"],edits=edits,lessons=len(lessons),
                costs=meter,trials=ordered)


if __name__=="__main__":
    print(json.dumps(train(*json.load(sys.stdin))))
