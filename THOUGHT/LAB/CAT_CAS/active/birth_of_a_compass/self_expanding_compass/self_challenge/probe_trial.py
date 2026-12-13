"""Train a probe ranking and check each purchased trial by a second implementation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to seek a counterexample to an inherited decision procedure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite catalogue rewiring and inherited phase programs in software
"""
from itertools import combinations
import sys
import numpy as np

from challenge import (PIN,HERE,SRC,SELECTION,STRATEGY,Builder,COLUMNS,check,cli,decisions,
                       digest,evidence,family,ident,language,lineage,load,menu,pool,rewire,
                       save,schedule,seal,select,transfers)
from routing import dispatch
from audit_inquiry import dictionary,replay
from meter_inquiry import solve

ARMS = ("learned","first","minority","opposition","direct")


def verify_tree(roles,columns,span):
    # Independent of Builder. For the two archived procedures the only
    # relevant pairs are those that disagree about an answer in context.
    i,j = np.triu_indices(len(roles),1)
    g,y = np.asarray(roles).T
    keep = (g[i]==g[j]) & (y[i]!=y[j])
    i,j = i[keep],j[keep]
    replies = np.asarray([c[3] for c in columns])
    cuts = replies[:,i]!=replies[:,j]
    def step(ids,credit,queued=()):
        answers = sorted(set(roles[s] for s in ids))
        if len(set(h for h,v in answers))==len(answers):
            return ["output",[list(t) for t in answers]]
        if not queued:
            if not credit:
                return ["unresolved",ids]
            live = np.zeros(len(roles),dtype=bool)
            live[ids] = True
            scope = live[i]&live[j]
            varying = [a for a,r in enumerate(replies) if len(set(r[ids]))>1]
            best = -1
            for count in range(1,min(credit,span)+1):
                for act in combinations(range(len(columns)),count):
                    if all(a not in varying for a in act):
                        continue
                    score = np.count_nonzero(scope & np.any(cuts[list(act)],axis=0))
                    if score>best:
                        best,queued = score,act
            if not queued:
                return ["unresolved",ids]
        a,*tail = queued
        r = columns[a][3]
        return ["query",a,[[v,step([s for s in ids if r[s]==v],credit-1,tail)]
                           for v in sorted(set(r[s] for s in ids))]]
    return step(list(range(len(roles))),2)


def trial(world,prop,pin):
    _,guard,archive,patterns = lineage()
    check(tuple(archive)==((1,(62,)),(2,(61,))) and all(p==1 for p in world.prices),
          "Different planners")
    builder = Builder(menu(world),patterns)
    check(dispatch(builder,guard)[0]==prop[0][4],"Forecast disagreement")
    plans = {str(s):builder.build(p) for s,p in enumerate(archive)}
    key = ident(vars(world))
    results = solve(world,dict(world=key,results=plans),pin)
    public = dictionary(world,False)
    wins = []
    for s in ("0","1"):
        tree = verify_tree(world.roles,public,int(s)+1)
        check(tree==plans[s]["tree"],"Planner reconstruction failed")
        def complete(node):
            return node[0]=="output" or (node[0]=="query" and all(complete(c) for _,c in node[2]))
        cost = replay(world,public,plans[s],results[s],pin+key,False)
        check((cost<=2)==complete(tree),"Invalid witness")
        wins.append(int(cost<=2))
    fail,alive = evidence(prop,wins)
    return dict(world=key,trees=ident(plans),receipts=results,won=wins,refutation=fail,
                removed=int((~alive).sum()),choice=prop[0][4],
                scores=sum(r["scores"] for r in plans.values()))


def train(write):
    rankers = list(language())
    sums = [[0,0] for _ in rankers]
    records = []
    for i in range(16):
        seed = 811000000+i
        worlds,actions,props = pool(seed,((2,0),(4,3))[i%2])
        features = [p[0] for p in props]
        outcomes = [trial(rewire(worlds,act),p,PIN) for act,p in zip(actions,props,strict=True)]
        for s,rule in zip(sums,rankers,strict=True):
            out = outcomes[select(features,rule)]
            s[0] += out["refutation"]
            s[1] += out["refutation"]*out["removed"]
        records.append(dict(seed=seed,actions=actions,features=features,outcomes=outcomes))
    index = max(range(len(sums)),key=lambda k:(*sums[k],-len(rankers[k])))
    rule = rankers[index]
    print("Guards",len(family()),"rankers",len(rankers),"chosen",
          [(COLUMNS[j],s) for j,s in rule],"training",sums[index],flush=True)
    data = dict(parent=(SRC/"route.holo").read_text(),family=family().tolist(),
                ranking=rule,features=COLUMNS,totals=sums,records=records)
    save("strategy.holo",seal(STRATEGY,data),write)


def summarize(group,level):
    reward = {a:[r["results"][a]["refutation"] for r in group] for a in ARMS}
    counts = {a:sum(vals) for a,vals in reward.items()}
    paired = {}
    for a in ARMS[1:]:
        d = np.asarray(reward["learned"])-reward[a]
        draws = np.random.default_rng(811040000+level).choice(d,(10000,len(d))).mean(axis=1)
        paired[a] = dict(wins=int((d>0).sum()),losses=int((d<0).sum()),
                         gain=float(d.mean()),ci=np.quantile(draws,[.025,.975]).tolist())
    passed = all(paired[a]["gain"]>=.1 and paired[a]["ci"][0]>0 for a in ("first","minority"))
    print(level,counts,"pass",passed,flush=True)
    return dict(counts=counts,paired=paired,passed=passed)


def assess(write,pin):
    selected = load("choices.holo",SELECTION,pin)
    strategy = load("strategy.holo",STRATEGY,selected["strategy"])
    check(digest(strategy["parent"].encode())==PIN and strategy["family"]==family().tolist(),
          "No lineage")
    survivors = {a:np.ones(len(family()),bool) for a in ARMS}
    groups = [[],[],[]]
    for (level,seed,size),stored in zip(transfers(),selected["rows"],strict=True):
        worlds,actions,props = pool(seed,size)
        features = [p[0] for p in props]
        picks = decisions(props,strategy["ranking"])
        check(stored["level"]==level and stored["seed"]==seed and picks==stored["selected"] and
              stored["inputs"]==ident((actions,features)) and
              ident(stored["choices"])==ident({a:actions[t] for a,t in picks.items()}),
              "Post-selection change")
        # A repeated choice gets the identical receipt and the same full cost.
        observed = {j:trial(rewire(worlds,actions[j]),props[j],pin) for j in sorted(set(picks.values()))}
        results = {a:observed[j] for a,j in picks.items()}
        for a,j in picks.items():
            survivors[a] &= evidence(props[j],results[a]["won"])[1]
        groups[level].append(dict(seed=seed,results=results,
                                  remaining={a:int(s.sum()) for a,s in survivors.items()}))
    levels = [summarize(g,j) for j,g in enumerate(groups)]
    data = dict(pin=pin,groups=groups,levels=levels,passed=all(s["passed"] for s in levels),
                rivals={a:family()[s].tolist() for a,s in survivors.items()})
    save("results.json",data,write)


if __name__=="__main__":
    phase = sys.argv.pop(1)
    action,n = {"train":(train,0),"schedule":(schedule,1),"assess":(assess,1)}[phase]
    action(*cli(n))
