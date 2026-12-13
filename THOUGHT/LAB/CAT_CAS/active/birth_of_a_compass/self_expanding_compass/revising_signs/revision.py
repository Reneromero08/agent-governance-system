"""Re-evaluate only the paid failures, then compare ranked trials on fresh sources.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn from the mistakes of the ranking that selects the next sign operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/"combining_signs"
sys.path.insert(0,str(SOURCE))
from sign_functions import baseline,check,compile_table,digest,divided,groups,ident,start
from rank_signs import Candidates,predict
from write_signs import restore
from choose_signs import measure
from prior_menus import compose,draw,rotation
from learn_order import Scores
from test_order import recount

FAILED = "17ee51a32aff69bdb5fb98ca2cd3da461992b7cc72e6863007351319de88b34a"


@lru_cache(None)
def previous():
    body,selected = restore(FAILED)
    check(not selected and body["weights"]==baseline()[0]["weights"]
          and not any(body["successes"]),"Wrong rejected update")
    return body


def revise():
    active = baseline()[1]
    loss = np.zeros(len(active),dtype=int)
    records = []
    for row in previous()["development"]:
        w = draw(2,row["seed"])
        check(ident(vars(w))==row["source"],"Source drift")
        for r in [row["paid"],*row["alternatives"]]:
            trial = r["outcome"]
            action = r["choice"]["action"]
            if len(action)==3:
                i,j,k = action
                z = rotation(compose(w,i,j),k)
            else:
                z = compile_table(w,action)
            check(ident(vars(z))==trial["world"],"Trial lost")
            if not trial["won"][1]:
                continue
            expected = int(not trial["won"][0])
            prediction = Scores(z).predictions(0)[active]
            check(prediction.tolist()==recount(z,active),"Independent vote mismatch")
            if "votes" in r["choice"]:
                check(int(prediction.sum())==r["choice"]["votes"],"Changed prediction")
            loss += prediction!=expected
            records.append([trial["world"],expected,ident(prediction.tolist())])
    kept = [a for i,a in enumerate(active) if loss[i]==loss.min()]
    return dict(errors=loss.tolist(),active=kept,evidence=records,
                trigger=bool(loss.min()<loss.max()))


class Revised(Candidates):
    def __init__(self,w,seed,active):
        super().__init__(w,seed)
        self.earlier = self.score
        self.score,checkgap = predict(w,self.cols,active)
        check(np.array_equal(checkgap,self.gap),"Gap drift")

    def former(self,ix):
        at = ix[np.argmax(self.earlier[ix])]
        return dict(action=self.ids[at].tolist(),options=len(ix),
                    votes=int(self.earlier[at]),simple=int(self.gap[at]))

    def choose(self,selected):
        picks = super().choose(selected)
        picks["frozen"] = self.former(self.family(selected))
        return picks


def compete():
    trace = revise()
    active = trace["active"]
    print("Revised",len(active),"min",min(trace["errors"]),"max",max(trace["errors"]),flush=True)
    cards = []
    if trace["trigger"]:
        for seed in range(851001000,851001008):
            w = draw(2,seed)
            divided(w)
            pool = Revised(w,seed,active)
            choices = []
            for g in range(len(groups())):
                ix = pool.family([g])
                choices.append(dict(frozen=pool.former(ix),revised=pool.take(ix)))
            cards.append((seed,w,pool.bill,choices))
    tally = {a:[0]*len(groups()) for a in ("frozen","revised")}
    logs = []
    for seed,w,bill,choices in cards:
        receipts = []
        for k,pair in enumerate(choices):
            observations = {a:measure(w,p,FAILED) for a,p in pair.items()}
            for a,r in observations.items():
                tally[a][k] += r["success"]
            receipts.append(observations)
        logs.append(dict(seed=seed,bill=bill,device=ident(vars(w)),trials=receipts))
    best = max(tally["revised"])
    won = best>0 and sum(tally["revised"])>sum(tally["frozen"])
    selected = [j for j,n in enumerate(tally["revised"]) if won and n==best]
    print("Trial",tally,"admitted",selected,flush=True)
    return dict(update=trace,tally=tally,development=logs,selected=selected,
                active=active if won else [],state=start()[1])
