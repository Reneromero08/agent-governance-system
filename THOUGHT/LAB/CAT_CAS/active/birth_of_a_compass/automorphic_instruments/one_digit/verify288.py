"""Reveal one column, choose a common second test per block and audit all rivals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify288.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict conditional rival partitions for measurement choice
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json

from blocks288 import PLAN, PANELS, TESTS, choose, collisions, families, measured
from design282 import check, save, pin
from instrument287 import archive
from verify287 import independent
from verify280 import panel

SEAL = "d352a2a753027f1275d10946463b522cb5bd91a0543dbeeb650dca694539919f"


def table(read,source,pairs):
    truth = {}
    for pair in pairs:
        truth[pair] = []
        for k in TESTS:
            bit = measured(read,pair,k)
            lo,hi = independent(source,pair,k)
            check(bit==int(lo>0)-int(hi<0),"independent rational replay")
            truth[pair].append(bit)
    return truth


def split(ids,values):
    return [[i for i in ids if values[i]==v] for v in sorted({values[i] for i in ids})]


def compare_masks(sign,actual):
    """Pair accounting within one primary. Keep direction and confidence separate."""
    out = Counter()
    mask = [tuple(int(v==0) for v in row) for row in actual]
    for pred,obs in zip(sign,actual,strict=True):
        out["sign_conflicts"] += sum(v!=0 and u!=v for u,v in zip(pred,obs,strict=True))
        out["zero_contrasts"] += pred.count(0)
        out["abstentions"] += obs.count(0)
        out["triangle_fail"] += int(pred[3]*pred[4]*pred[5]!=1)
    for i,j in combinations(range(len(actual)),2):
        s,t,m = sign[i]==sign[j], actual[i]==actual[j],mask[i]==mask[j]
        out["pairs"] += 1
        out["same_sign"] += s
        out["same_ternary"] += t
        out["same_mask"] += m
        out["gained"] += s and not t
        out["lost"] += t and not s
        out["gained_by_mask"] += s and not m
    out["singletons_full"] += sum(n==1 for n in Counter(map(tuple,actual)).values())
    out["singletons_sign"] += sum(n==1 for n in Counter(map(tuple,sign)).values())
    out["codes_full"] += len(set(map(tuple,actual)))
    out["codes_sign"] += len(set(map(tuple,sign)))
    return out


def grade(group,truth,pred):
    names = list(pred)
    losses = Counter()
    singleton = Counter()
    first = 0
    wrong_edge = Counter()
    opportunities = 0
    hindsight = [[0]*6 for _ in TESTS]
    events, masks, actions = [],Counter(),Counter()
    violations = episodes = changed = 0
    for a,ids in families(group):
        obs = {b:truth[a,b] for b in ids}
        masks.update(compare_masks([pred["sign"][a,b] for b in ids],list(obs.values())))
        for k in TESTS:
            opened = {b:obs[b][k] for b in ids}
            for block in split(ids,opened):
                n = len(block)
                first += n*(n-1)
                episodes += n
                # Commit all actions for this block before grading any of them.
                picks = {}
                for name in names:
                    rows = [pred[name][a,b] for b in block]
                    t = choose(rows,k)
                    picks[name] = t
                    violations += n*int(t==k or t!=choose(rows[::-1],k))
                actions[picks["learner"]] += n
                changed += n*int(picks["learner"]!=picks["frozen"])
                # The remaining columns are audit information from here on.
                costs = {}
                for j in TESTS:
                    if j==k:
                        continue
                    costs[j] = collisions(obs[b][j] for b in block)
                    hindsight[k][j] += costs[j]
                    for b,c in combinations(block,2):
                        same = obs[b][j]==obs[c][j]
                        opportunities += 1
                        for name in names:
                            wrong_edge[name] += same!=(pred[name][a,b][j]==pred[name][a,c][j])
                picks["oracle"] = min(costs,key=lambda j:(costs[j],j))
                for name,t in picks.items():
                    parts = split(block,{b:obs[b][t] for b in block})
                    check(sorted(b for p in parts for b in p)==block,"lost hypothesis")
                    losses[name] += costs[t]
                    singleton[name] += sum(len(p)==1 for p in parts)
                    check(costs[t]==sum(len(p)*(len(p)-1) for p in parts),"collision count")
                t = picks["learner"]
                final = split(block,{b:obs[b][t] for b in block})
                # Intersection of all valid per-path substitutions. A replacement
                # must separate every rival revived when test t is erased.
                substitutes = [j for j in costs if j!=t and all(
                    obs[b][j]!=obs[c][j] for b,c in combinations(block,2)
                    if obs[b][t]!=obs[c][t])]
                events.append(dict(primary=a,opening=k,letter=opened[block[0]],block=block,
                    choices=picks,final=final,ordered_rivals=costs,
                    common_replacements=substitutes))
    fixed = [min((hindsight[i][j],j) for j in TESTS if i!=j)[1] for i in TESTS]
    losses["fixed"] = sum(hindsight[i][j] for i,j in enumerate(fixed))
    baseline = min([m for m in names if m!="learner"]+["fixed"],key=lambda m:losses[m])
    n = len(group[0])
    check(episodes==12*n*n and masks["pairs"]==n*n*(n-1),"finite census")
    def arm(m):
        trained = m in ("learner","isotonic","sham")
        return dict(value=losses[m]/episodes,costs=dict(train_coefficients=8778 if trained else 0,
            updates=4332 if m in ("learner","sham") else 0,public_means_per_episode=3*(n+1),
            catalogue_replies_per_episode=2*n,mystery_replies=2))
    pair = dict(candidate=arm("learner"),baseline=arm(baseline),valid=violations==0,
        uncertainty=0,signal=max(0,losses["frozen"]-losses["learner"])/episodes,
        noise=violations/episodes)
    summary = dict(episodes=episodes,first=first,losses=losses,baseline=baseline,fixed=fixed,
        exact_ids=singleton,masks=masks,actions=actions,changed=changed,
        edge_errors=wrong_edge,edges=opportunities,blocks=len(events),
        replaceable_splits=sum(bool(e["common_replacements"]) and len(e["final"])>1 for e in events),
        splits=sum(len(e["final"])>1 for e in events),
        catalogue_reads=sum((n+len(e["block"]))*len(e["block"]) for e in events))
    return pair,summary,events


def run():
    check(pin("sealed288.json")==SEAL,"seal")
    data = json.loads(Path("sealed288.json").read_bytes())
    check(pin(PLAN)==data["plan"] and pin("relay288.holo")==data["policy"],"policy")
    check(all(pin(p)==h for p,h in data["inputs"].items()),"inputs")
    pairs = [(a,b) for g in PANELS[1:] for a,ids in families(g) for b in ids]
    check(pairs==list(map(tuple,data["pairs"])),"catalogue")
    pred = {m:dict(zip(pairs,rows,strict=True)) for m,rows in data["predictions"].items()}
    truth = table(archive(),panel(),pairs)
    result = dict(seal=SEAL,policy=data["policy"],panels={},events=[],replies=list(truth.values()))
    ledger = dict(plan_sha256=data["plan"],trials=["seed288-partition"],rows={})
    for g,key in zip(PANELS[1:],json.loads(PLAN.read_bytes())["holdouts"],strict=True):
        row,summary,events = grade(g,truth,pred)
        ledger["rows"][key] = row
        result["panels"][key] = summary
        result["events"].extend(events)
        print(key,summary["losses"],summary["masks"])
    save("events288.json",result)
    save("pairs288.json",ledger)


if __name__=="__main__":
    run()
