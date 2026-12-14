"""One paid observation per job, plus evaluator-only comparisons.

FRAME: calibration
CONSTRUCTION INPUTS: action 17 then only the executed trit and its price
VERIFICATION INPUTS: exact calls, other action charges, decision traces and matched seeds
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect and repair a limitation of an inherited learning rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from collections import Counter
from random import Random
from statistics import median_low
from bench42 import (require, books, rivals, live, vote, interval, TRAIN, TEST, BAGS,
                     PRIMARY, STRESS, LENGTH, bill)
from memory42 import (record, fetch, parent, source, ident, READER, GUARD,
                      save_edit, recover)
from revision42 import Revision, sparse
from lag40 import Lag

FILES = ("revision42.py","bench42.py","evaluate42.py","memory42.py","proof42.py",
         "Race.lean","protocol.md")
GRID = (3,6,9,12,15,18,21)
MODES = ("learn","fixed","blind","veto")
EXTERNAL = ("16","17","join","Q8","guard","parent","wide","static","recent")
CONTROLS = EXTERNAL+("fixed","blind","veto")


def direct(book,symbols,patch=None):
    """A fixed development rule, or always re-estimate length from the last 3 runs."""
    arms,hist,turns = [17],[],[]
    last = 0
    extra = 0
    meter = Counter()
    for t,(_,_,_,site) in enumerate(book[:-1]):
        a = arms[-1]
        x = vote(symbols,a,site[a])
        hist.append(x)
        if patch is None:
            extra += 1
            if x and last and x!=last:
                turns.append(t)
                turns = turns[-4:]
                if len(turns)>1:
                    d = median_low([r-l for l,r in zip(turns,turns[1:])])
                    extra += len(turns)-1
            last = x or last
            nxt = sparse(hist,(d,-1),a,meter) if len(turns)>1 else 16 if last<0 else 17
        else:
            nxt = sparse(hist,patch,a,meter)
        arms.append(nxt)
    cost = bill(book,arms)
    return cost,cost+extra+sum(meter.values())


def simulate(book,policy,params,seed,mode,fixed,verify=None):
    agent = Revision(params,seed,mode,fixed)
    coins_rng = Random(seed)
    traces,coins = [],[]
    fees = changes = 0
    for t,(_,_,prices,sites) in enumerate(book):
        a = agent.arm
        require(a in (16,17),"arm")
        fee,site = prices[a],sites[a]
        if verify is not None:
            jobs,code,rule = verify
            require(live(jobs[t],a,code,rule)==(fee,site),"live")
        fees += fee
        if agent.pending is not None:
            old,new,chosen = agent.pending
            require({old,new}=={16,17} and chosen==a,"disagreement")
            require(a==(old,new)[coins_rng.getrandbits(1)],"private randomization")
            coins.append((t+1,int(a==new),fee))
        x = vote(policy[0],a,site)
        if t+1<len(book):
            nxt = agent.advance(x,fee)
            require(nxt==agent.arm,"action")
            changes += int(nxt!=a)
        traces.append((a,x,fee,agent.patch))
    work = dict(agent.work)
    require(all(v>=0 for v in work.values()) and sum(work.values())>=len(book)-1,"unpriced")
    require(work.get("rng",0)==len(coins),"draws")
    if mode!="blind":
        trial = None
        for e in agent.events:
            if e["kind"]=="propose":
                require(trial is None and e["errors"]>=3 and e["strength"]>=0.75,"diagnosis")
                trial = e
                continue
            require(trial and trial["patch"]==e["patch"] and trial["t"]<e["t"],"timing")
            draws = [(new,fee) for t,new,fee in coins if trial["t"]<t<=e["t"]]
            new = sum(a for a,_ in draws)
            score = sum(2*(1-2*a)*(f-85) for a,f in draws)
            require((len(draws),new,score)==(e["n"],e["new"],e["score"]),"score")
            ok = score>20 and 0<new<len(draws) and len(draws)>=6
            kind = ("veto" if mode=="veto" else "install") if ok else "reject"
            require(e["kind"]==kind,"resolution")
            trial = None
    return dict(base=fees+changes+len(book)-1,priced=fees+changes+sum(work.values()),
                work=work,changes=changes,trace=ident(traces),events=agent.events,
                draws=len(coins),new=sum(c[1] for c in coins)),traces


def practice(data):
    code,rule,policy,params = data[:4]
    static,fixed = Counter(),Counter()
    spent = 0
    example = None
    for j in range(12):
        seed = TRAIN+10*j
        for name,jobs,b in books(seed,code,rule,True):
            spent += sum(sum(row[2][16:]) for row in b)
            for d in GRID:
                static[d] += direct(b,policy[0],(d,-1))[1]
                fixed[d] += simulate(b,policy,params,seed+3,"fixed",d)[0]["priced"]
            if example is None:
                log,t = simulate(b,policy,params,seed+3,"learn",1)
                for e in log["events"]:
                    if e["kind"]=="install":
                        example = dict(seed=seed,family=name,event=e,trace=log["trace"])
                        break
    require(example is not None,"no development write to audit")
    return dict(example=example,static=static.most_common(),fixed=fixed.most_common(),
                paid_pairs=spent,inputs=source(*FILES))


def freeze(mode,data):
    from proof42 import proof
    practice_record = practice(data)
    patch = tuple(practice_record["example"]["event"]["patch"])
    print("development",practice_record["example"],practice_record["static"],
          practice_record["fixed"],flush=True)
    memory = save_edit(patch,data[2],data[3])
    return record("reader42.holo",mode,dict(program=memory,practice=practice_record,
                                          guard=GUARD,proof=proof()))


def restore(training,data):
    obj = fetch("reader42.holo",training)
    p = obj["practice"]
    require(p["inputs"]==source(*FILES) and obj["guard"]==GUARD,"inputs")
    code,rule,policy,params = data[:4]
    patch = recover(obj["program"],policy,params)
    ex = p["example"]
    require(list(patch)==ex["event"]["patch"],"wrong patch")
    for name,jobs,b in books(ex["seed"],code,rule,True):
        if name!=ex["family"]:
            continue
        # Replay to the installation with no saved observations or hidden state.
        agent = Revision(params,ex["seed"]+3)
        trace = []
        for i,j in enumerate(jobs):
            arm = agent.arm
            fee,site = live(j,arm,code,rule)
            x = vote(policy[0],arm,site)
            if i+1<len(jobs):
                agent.advance(x,fee)
            if i+1==ex["event"]["t"]:
                require(agent.patch==patch,"restarted at a different patch")
                agent.patch = patch
            trace.append((arm,x,fee,agent.patch))
        require(ident(trace)==ex["trace"],"lost continuation")
        return p["static"][-1][0],p["fixed"][-1][0]
    raise ValueError("development source")


def audit_choice(t,trace,book,symbols,params,patch):
    """At decision t, intervene and lock this strategy for the next 64 jobs.

    Each branch pays its own future outcomes. No trial continues here.
    This offline diagnostic is separate from all online measurements.
    """
    arm = trace[t-1][0]
    hist = [row[1] for row in trace[max(0,t-128):t]]
    work = Counter()
    if patch is None:
        reg = Lag(params)
        for x in hist[-(params[0]+params[1]):-1]:
            reg.advance(x)
    total = 0
    for i in range(t,t+64):
        if patch is None:
            z,_ = reg.advance(hist[-1])
            nxt = 16 if z<0 else 17 if z>0 else arm
        else:
            nxt = sparse(hist,patch,arm,work)
        total += book[i][2][nxt]+int(arm!=nxt)+1
        arm = nxt
        hist.append(vote(symbols,arm,book[i][3][arm]))
        hist = hist[-128:]
    return total,total+sum(work.values())+64*(params[0]-1)*int(patch is None)


def probes(events,trace,b,policy,params):
    rows = []
    for e in events:
        t = e["t"]
        if e["kind"] not in ("reject","install") or t+64>len(b):
            continue
        old = trace[t-2][3] if t>1 else None
        new = tuple(e["patch"])
        a,c = [audit_choice(t,trace,b,policy[0],params,p) for p in (old,new)]
        rows.append((t,e["kind"],a[0]-c[0],a[1]-c[1]))
    return rows


def compare(data,seed,jobs,b,static,fixed):
    code,rule,policy,params,guard,peer = data
    base,cost = rivals(b,policy,params,guard,peer)
    base["static"],cost["static"] = direct(b,policy[0],(static,-1))
    base["recent"],cost["recent"] = direct(b,policy[0])
    modes = {}
    for key in MODES:
        audit = (jobs,code,rule) if key=="learn" else None
        result,trace = simulate(b,policy,params,seed+3,key,fixed,audit)
        base[key],cost[key] = result["base"],result["priced"]
        if key=="learn":
            learned = result
            first = next((e["t"] for e in learned["events"] if e["kind"]=="install"),len(b))
            actions = [a for a,_,_,_ in trace]
            hidden = [(None,None,{a:r[2][a]},{a:r[3][a]}) for a,r in zip(actions,b,strict=True)]
            log,_ = simulate(hidden,policy,params,seed+3,key,fixed)
            # No unchosen access is permitted in the replay, including the audit.
            require(log==result,"masked execution")
            learned["probes"] = probes(learned["events"],trace,b,policy,params)
        if key=="veto":
            require(actions[:first]==[t[0] for t in trace[:first]],"veto diverged early")
            require(all(t[3] is None for t in trace),"veto wrote")
            require(cost[key]==cost["learn"] or first<len(b),"no edit divergence")
        modes[key] = dict(trace=result["trace"],events=ident(result["events"]),
                          installs=sum(e["kind"]=="install" for e in result["events"]))
    return dict(cost=cost,base=base,learner=learned,controls=modes)


def brief(items):
    def total(key):
        return {k:sum(r[key][k] for r in items) for k in ("learn",)+CONTROLS}
    events = [r["learner"]["events"] for r in items]
    installed = [[e for e in row if e["kind"]=="install"] for row in events]
    patches = Counter(str(e["patch"][0]) for row in installed for e in row)
    return dict(cost=total("cost"),base=total("base"),streams=len(items),
                edited=sum(bool(row) for row in installed),
                repeated=sum(len({tuple(e["patch"]) for e in row})>=2 for row in installed),
                events=dict(Counter(e["kind"] for row in events for e in row)),
                delays=dict(patches),draws=sum(r["learner"]["draws"] for r in items),
                new=sum(r["learner"]["new"] for r in items),
                wins=sum(r["cost"]["learn"]<r["cost"]["veto"] for r in items),
                losses=sum(r["cost"]["learn"]>r["cost"]["veto"] for r in items),
                work=dict(sum((Counter(r["learner"]["work"]) for r in items),Counter())))


def evaluate(mode,training,data):
    static,fixed = restore(training,data)
    print("development locks",static,fixed,flush=True)
    bags = []
    for j in range(BAGS):
        seed = TEST+10*j
        bag = {name:compare(data,seed,jobs,b,static,fixed)
               for name,jobs,b in books(seed,*data[:2])}
        require(tuple(bag)==PRIMARY+STRESS,"incomplete")
        bags.append(bag)
        if (j+1)%16==0:
            print("replayed",j+1,flush=True)
    stats = {k:brief([b[k] for b in bags]) for k in PRIMARY+STRESS}
    stats["combined"] = brief([b[k] for b in bags for k in PRIMARY])
    ci = {}
    for field in ("cost","base"):
        rows = [{k:sum(b[name][field][k] for name in PRIMARY) for k in ("learn",)+CONTROLS}
                for b in bags]
        for group,keys in (("all",CONTROLS),("external",EXTERNAL),("parent",("parent",)),
                           ("fixed",("fixed",)),("veto",("veto",)),("blind",("blind",))):
            ci[field+"_"+group] = interval(rows,keys)
    for key,row in stats.items():
        print(key,row["edited"],row["repeated"],row["events"],row["cost"],flush=True)
    print("paired",ci,flush=True)
    return record("transfer42.holo",mode,dict(training=training,reader=READER,
                  sources=source(*FILES),stats=stats,intervals=ci,bags=bags))
