"""New blind transfer of the generated lag rule, with independent live-call checks.

FRAME: calibration
CONSTRUCTION INPUTS: current halt site, signed history, two inherited weight slots and one new slot
VERIFICATION INPUTS: unseen durations, prefix controls, direct lag sums and independently graded calls
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from random import Random
from collections import Counter, defaultdict
import sys
from grade40 import (Judge, cold, seal, ident, sources, ORDERS, switched, flipped, session,
                     port, solve, reference, require)
from practice40 import paired, blocks
from trust40 import vote
from lag40 import Lag, serve
from slot40 import recover_lag

READER = "4e363a8326013757844cc1c213ffd70f4ae85665206ab8fc380d05e89ce2a4b3"
SCHEDULES = ("3","5","7","9")
RIVALS = ("learned","neon","cross","tuned2")


def schedules(seed):
    rng = Random(seed+1)
    for k in (3,5,7,9,11,13):
        yield str(k),blocks(k,rng.getrandbits(1),96)
    for label,p in (("random",5),("persistent90",1),("alternating90",9)):
        seq = [rng.getrandbits(1)]
        for _ in range(95):
            seq.append(seq[-1]^int(rng.randrange(10)<p))
        yield label,seq


def replay(jobs,judge,params,events,price):
    # Re-run the purchased action only. Reconstruct every agreement
    # from the raw chronological votes, independently of the expiry logic.
    length,window,prior,threshold,fallback = params
    reg = Lag(params)
    hist = [0]*(window+length)
    arm,bill = 17,0
    for i,(row,q,seed) in enumerate(jobs):
        x,op = port(row,q,seed)
        ans,fee,_,_,_,_,site = solve(judge.code,judge.rule,arm,x,op)
        require(reference(row,q)==ans and fee[2]==op.calls,"answer")
        bill += sum(fee)
        if i+1==len(jobs):
            break
        signal = vote(judge.policy[0],arm,site)
        target,d = reg.advance(signal)
        hist.append(signal)
        best = 0
        strength = 0
        direction = fallback*signal
        for k in range(1,length+1):
            products = [hist[-j]*hist[-j-k] for j in range(1,window+1)]
            c = sum(products)
            n = window-products.count(0)
            require((reg.credit[k-1],reg.count[k-1])==(c,n),"rolling register")
            if hist[-k] and c and c*c/(n+prior)>max(threshold/4,strength):
                strength,best = c*c/(n+prior),k
                direction = hist[-k]*(1 if c>0 else -1)
        require((direction,best)==(target,d),"selected lag")
        nxt = 16 if target<0 else 17 if target>0 else arm
        require(events[i]==(arm,signal,target,d,nxt),"policy changed")
        bill += 1+int(nxt!=arm)
        arm = nxt
    require(bill==price,"total")


def evaluate(jobs,book,judge,params,tuned):
    measured = judge.compare(book)[0]
    price,sw,events = serve(book,judge.policy,params)
    replay(jobs,judge,params,events,price)
    benchmark = measured["cost"]
    hist = Counter(str(e[3]) for e in events)
    totals = {k:benchmark[k] for k in ("learned","neon","cross","reader39","linear","oracle")}
    totals.update(online=price,tuned2=serve(book,judge.policy,tuned)[0],switches=sw,
                  priced=price+(len(book)-1)*(params[0]-1),
                  hold=sum(e[2]==0 for e in events),fallback=hist["0"],
                  reverse=sum(e[1]*e[2]<0 for e in events))
    return dict(cost=totals,fixed=measured["fixed"],lags=dict(hist),trace=ident(events))


def combined(rs):
    out,lags = Counter(),Counter()
    for r in rs:
        out.update(r["cost"])
        lags.update(r["lags"])
    return dict(cost=dict(out),fixed=list(map(sum,zip(*(r["fixed"] for r in rs),strict=True))),
                lags=dict(lags))


def ratio(rows):
    totals = {k:sum(r["cost"][k] for r in rows) for k in RIVALS+("online",)}
    leader = min(RIVALS,key=totals.__getitem__)
    return leader,round(1e6*(1-totals["online"]/totals[leader]))


def summarize(rows):
    leader,ppm = ratio(rows)
    gaps = [r["cost"][leader]-r["cost"]["online"] for r in rows]
    summary = combined(rows)
    return dict(**summary,best=leader,gain_ppm=ppm,wins=sum(g>0 for g in gaps),
                losses=sum(g<0 for g in gaps),ties=gaps.count(0),worst=min(gaps))


def report(key,summary):
    r = summary["cost"]
    print(key,r["online"],r["learned"],r["cross"],r["neon"],r["tuned2"],
          summary["best"],summary["gain_ppm"],flush=True)


def test(mode,data):
    judge = Judge(data)
    params,tuned = recover_lag(READER,judge.policy)
    records = defaultdict(list)
    bags = []
    for i in range(64):
        seed = 4100000+10*i
        jobs = list(session("front",seed,96,7,11))
        rev = [flipped(r,1) for r in jobs]
        alternatives = [paired(group,judge.code,judge.rule) for group in (jobs,rev)]
        for label,sides in schedules(seed):
            book = [alternatives[s][j] for j,s in enumerate(sides)]
            actual = [(jobs,rev)[s][j] for j,s in enumerate(sides)]
            result = evaluate(actual,book,judge,params,tuned)
            records[label].append(dict(seed=seed,**result))
        bags.append(combined([records[key][-1] for key in SCHEDULES]))
        if (i+1)%16==0:
            print("checked bags",i+1,flush=True)
    total = summarize(bags)
    report("four rhythms",total)
    rng = Random(4100999)
    draws = sorted(ratio([rng.choice(bags) for _ in bags])[1] for _ in range(2000))
    ci = (draws[50],draws[1949])
    totals = total["cost"]
    passed = 100*totals["online"]<=97*totals[total["best"]] and ci[0]>0
    print("paired interval",ci,passed,total,flush=True)
    for j,order in enumerate(ORDERS):
        for i in range(10):
            seed = 4110000+1000*j+10*i
            jobs,_ = switched(seed,order,False)
            book = paired(jobs,judge.code,judge.rule)
            records["switched"].append(dict(seed=seed,**evaluate(jobs,book,judge,params,tuned)))
    summary = {k:summarize(rows) for k,rows in records.items()}
    for k,v in summary.items():
        report(k,v)
    return seal("lag41.holo",mode,dict(reader=READER,primary=total,interval=ci,passed=passed,
              summary=summary,records=dict(records),inputs=sources("test41.py","grade40.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    test(sys.argv[1],cold())
