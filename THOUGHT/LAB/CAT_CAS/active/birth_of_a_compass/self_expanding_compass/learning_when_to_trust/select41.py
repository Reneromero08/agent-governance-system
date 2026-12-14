"""Run the sealed null-calibrated cutoff and the unchanged discounted peer.

FRAME: calibration
CONSTRUCTION INPUTS: a measured history threshold and the realized halt site
VERIFICATION INPUTS: new paired nulls, patterns, repeated changes, direct calls and Q8 comparison
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from collections import Counter, defaultdict
from random import Random
import sys
from grade40 import (Judge, cold, require, seal, load, sources, ident, ORDERS, session, flipped,
                     switched)
from practice40 import blocks, paired
from guard41 import READER, peer27, recover_lag, PIN27, serve
from test41 import replay
from audit40 import SWITCH

GUARD = "ee3b0dd1c1910192a650b1bd16df5497614f4179fcfdd4f67402394ab8f635c3"
PATTERN = ("steady","alternate","3","5","7","9")


def orders(seed):
    rng = Random(seed+1)
    yield "random",[rng.getrandbits(1) for _ in range(96)]
    yield "steady",[rng.getrandbits(1)]*96
    for key,k in zip(PATTERN[1:],(1,3,5,7,9),strict=True):
        yield key,blocks(k,rng.getrandbits(1),96)
    yield "changes",sum((blocks(16 if i%2==0 else 1,rng.getrandbits(1),16)
                         for i in range(6)),[])


def retrospective(judge,peer):
    # New control on the old outcomes. It played no part in selecting the rule.
    old = load("switch40.holo",SWITCH)
    records = []
    for r in old["primary"]["records"]:
        jobs,_ = switched(r["seed"],ORDERS[r["order"]],False)
        book = paired(jobs,judge.code,judge.rule)
        result = judge.compare(book)[0]["cost"]
        require(result==r["cost"],"changed earlier scores")
        records.append(dict(seed=r["seed"],learned=result["learned"],old=result["neon"],
                       q8=peer(book)["total"],matched_start=peer(book,17,16)["total"]))
    summary = {k:sum(r[k] for r in records) for k in ("learned","old","q8","matched_start")}
    print("retrospective Q8",summary,flush=True)
    return dict(records=records,summary=summary)


def combine(rows):
    c = Counter()
    for r in rows:
        c.update(r)
    return dict(c)


def fraction(c):
    return round(1e6*c["active"]/c["opportunities"])


def evaluate(mode,data):
    judge = Judge(data)
    peer = peer27()
    online,_ = recover_lag(READER,judge.policy)
    cal = load("guard41.holo",GUARD)
    require(cal["reader"]==READER and cal["peer"]==PIN27 and
            sources(*cal["inputs"])==cal["inputs"],"calibration")
    params = tuple(cal["params"])
    require(params[:3]==online[:3] and params[4]==0,"override scope")
    past = retrospective(judge,peer)
    records = defaultdict(list)
    traces = []
    for i in range(96):
        seed = 4130000+10*i
        pool = list(session("front",seed,96,7,11))
        pool = pool,[flipped(r,1) for r in pool]
        books = [paired(jobs,judge.code,judge.rule) for jobs in pool]
        for key,sides in orders(seed):
            jobs = [pool[s][j] for j,s in enumerate(sides)]
            book = [books[s][j] for j,s in enumerate(sides)]
            before = judge.compare(book)[0]
            cost,n,events = serve(book,judge.policy,params)
            replay(jobs,judge,params,events,cost)
            raw,_,unfiltered = serve(book,judge.policy,online)
            q8 = peer(book)
            active = sum(e[3]!=0 for e in events)
            require(active==sum(e[2]!=0 for e in events),"activity")
            row = dict(guard=cost,old=before["cost"]["learned"],lag=raw,
                  a=before["fixed"][0],b=before["fixed"][1],cross=before["cost"]["cross"],
                  q8=q8["total"],q8_active=len(events)-q8["suppressed_steps"],
                  switches=n,active=active,opportunities=len(events),
                  raw_active=sum(e[2]!=0 for e in unfiltered))
            records[key].append(row)
            traces.append((seed,key,ident(events)))
        if (i+1)%24==0:
            print("checked",i+1,flush=True)
    rows = {k:combine(v) for k,v in records.items()}
    by_bag = [combine(records[k][i] for k in PATTERN) for i in range(96)]
    rows["patterns"] = combine(by_bag)
    ci = {}
    rng = Random(4130999)
    draws = [[rng.randrange(96) for _ in range(96)] for _ in range(2000)]
    for k,items in (("random",records["random"]),("patterns",by_bag)):
        samples = sorted(round(1e6*sum(items[i]["active"] for i in ids)/
                          sum(items[i]["opportunities"] for i in ids)) for ids in draws)
        ci[k] = [samples[50],samples[1949]]
    for k,v in rows.items():
        print(k,fraction(v),v["guard"],v["lag"],v["q8"],min(v["a"],v["b"]),flush=True)
    pat = rows["patterns"]
    passed = (fraction(rows["random"])<=150000 and fraction(pat)>=500000
              and pat["guard"]<min(pat["a"],pat["b"]))
    print("activity intervals ppm",ci,"selective",passed,flush=True)
    return seal("select41.holo",mode,dict(reader=READER,calibration=GUARD,peer=PIN27,earlier=past,
           scores=rows,intervals=ci,passed=passed,records=dict(records),traces=ident(traces),
           inputs=sources("select41.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    evaluate(sys.argv[1],cold())
