"""Learn from later deployments and replay transfer without changing the learned program.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
"""
from functools import lru_cache
import sys
import numpy as np

from trial_worlds import PREV
from evidence_value import (ANCHOR,FEATURES,archive,check,current,features,ident,initial,
                            inspect,programs,release,select,syntax,update)
from policy_value import KIND,PLAN,cli,fit,load,restart,save,seal
from measure_value import (campaign,check_campaign,future,observe_trial,outcome,
                           pick,pool_of,transfers)
from growth import ancestor
from check_share import history


def develop(seed,n):
    blocks,receipts = [],[]
    for step in range(3):
        worlds,views = pool_of(seed,n,step)
        rows = [observe_trial(w,ANCHOR) for w in worlds]
        receipts.append(rows)
        blocks.append((views,[r["won"] for r in rows]))
    worlds = list(future(seed,n,False))
    later = [inspect(w) for w in worlds]
    answers = [observe_trial(w,ANCHOR) for w in worlds]

    @lru_cache(None)
    def columns(step,view):
        return [features(ob,view) for ob in blocks[step][0]]

    @lru_cache(None)
    def score(state,expanded):
        return outcome([release(view,state,expanded) for view in later],[a["won"] for a in answers])

    def play(rule,prior=False):
        rank,live,expand = rule
        state = initial()
        path = []
        for step,(views,won) in enumerate(blocks):
            if prior:
                j = pick(views,state,rule,"inherited")
            else:
                j = select(columns(step,current(state if live else initial(),expand)),rank)
            path.append(j)
            state = update(state,views[j],won[j])
        return score(state,expand),path
    return play,dict(seed=seed,n=n,purchases=receipts,later=answers)


def fit_strategy(write):
    data = archive()
    check(data["trigger"],"No repeated refutations and avoidable ignorance")
    options = programs()
    scores = [[0,0] for p in options]
    development = []
    for i in range(16):
        play,record = develop(817000000+100*i,(4,8)[i%2])
        for totals,program in zip(scores,options,strict=True):
            (good,bad),_ = play(program)
            totals[0] += good
            totals[1] += bad
        development.append(record)
    idx = max(range(len(options)),key=lambda j:(scores[j][0],-scores[j][1],-len(options[j][0])))
    program = options[idx]
    print("Search",len(scores),idx,scores[idx],program,
          [(FEATURES[j],s) for j,s in program[0]],flush=True)
    validation = []
    before,after = [0,0],[0,0]
    for i in range(12):
        play,record = develop(817100000+100*i,(4,8)[i%2])
        old,path0 = play((data["ranking"],0,1),True)
        new,path1 = play(program)
        for k in (0,1):
            before[k] += old[k]
            after[k] += new[k]
        validation.append(dict(record,before=old,after=new,path0=path0,path1=path1))
    kept = after[0]>before[0] and after[1]<=before[1]
    print("Validation",before,after,"admit",kept,flush=True)
    weights,cost = fit(idx) if kept else (None,None)
    body = dict(parent=(PREV/"strategy.holo").read_text(),archive=data,
                expressions=[syntax(j) for j in data["second"]],options=ident(options),
                scores=scores,development=development,validation=validation,winner=idx,
                instruction=ident(program),program=program,kept=kept,weights=weights,
                before=before,after=after,native=ident(weights),fit=cost)
    pin = save("learning.holo",seal(KIND,body),write)
    check(restart(pin)[1]==program,"Decision lost after fit")


def plan(write,pin):
    model,rule = restart(pin)
    rows = []
    for seed,n in transfers():
        rows.append(campaign(seed,n,rule,pin))
        if len(rows)%64==0:
            print("Sealed decisions",len(rows),flush=True)
    save("testing.holo",seal(PLAN,dict(parent=pin,rows=rows)),write)


def summarize(episodes,level):
    arms = episodes[0]["tallies"].keys()
    totals = {a:list(map(sum,zip(*(e["tallies"][a] for e in episodes)))) for a in arms}
    comparisons = {}
    for a in arms:
        deltas = np.asarray([r["tallies"]["learned"][0]-r["tallies"][a][0] for r in episodes])/4
        sims = np.random.default_rng(821000000+level).choice(deltas,(10000,64)).mean(axis=1)
        comparisons[a] = dict(mean=float(deltas.mean()),ci=np.quantile(sims,[.025,.975]).tolist(),
                              wins=int((deltas>0).sum()),losses=int((deltas<0).sum()))
    passed = totals["learned"][1]==0 and all(comparisons[a]["mean"]>=.1 and
              comparisons[a]["ci"][0]>0 for a in ("inherited","first"))
    print("Level",level,totals,passed,flush=True)
    return dict(total=totals,compared=comparisons,passed=passed)


def assess(write,pin):
    bought = load("testing.holo",PLAN,pin)
    model,active = restart(bought["parent"])
    groups = [[],[],[]]
    for j,((seed,n),row) in enumerate(zip(transfers(),bought["rows"],strict=True)):
        check((row["seed"],row["n"])==(seed,n),"Substituted task")
        worlds,actions,bill = check_campaign(row,active,bought["parent"])
        records = [observe_trial(w,pin,True) for w in worlds]
        check(all(r["feasible"] for r in records[:4]) and not records[4]["feasible"],
              "Mislabeled feasibility")
        won = [r["won"] for r in records]
        actions["direct"] = [r["direct"] for r in records]
        tallies = {a:outcome(seq[:4],won[:4]) for a,seq in actions.items()}
        tallies["exact"] = sum(r["feasible"] for r in records[:4]),0
        controls = {}
        for a,seq in actions.items():
            controls[a] = []
            for decision,r in zip(seq[4:],records[4:],strict=True):
                # A failed planner cannot release. Distinguish that refusal
                # from a decision rule declining to nominate any plan.
                served = decision>=0 and r["won"][decision]==1
                controls[a].append(dict(nomination=decision,served=served,feasible=r["feasible"],
                                        correct=served==bool(r["feasible"])))
        groups[j//64].append(dict(seed=seed,choices=actions,tallies=tallies,controls=controls,
                                  releases=records,all_trial_scores=bill))
        if (j+1)%64==0:
            print("Checked",j+1,flush=True)
    levels = [summarize(g,k) for k,g in enumerate(groups)]
    weights = model["weights"] if model["kept"] else None
    retention = history(dict(ancestor()[0],weights=weights)) if weights is not None else None
    result = dict(tests=pin,groups=groups,levels=levels,retention=retention,
                  passed=model["kept"] and all(v["passed"] for v in levels))
    save("assessment.json",result,write)


if __name__=="__main__":
    phase = sys.argv.pop(1)
    f,n = {"fit":(fit_strategy,0),"plan":(plan,1),"assess":(assess,1)}[phase]
    f(*cli(n))
