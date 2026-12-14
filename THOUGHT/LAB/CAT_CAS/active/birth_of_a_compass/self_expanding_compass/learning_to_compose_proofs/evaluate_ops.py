"""Cold scores at three common work limits. Never train on these data.

FRAME: calibration
CONSTRUCTION INPUTS: immutable Reader 37 and the visible offers
VERIFICATION INPUTS: candidate maps on disjoint draws, independent class tests
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from collections import Counter
from sys import argv
from relations import need
from program import run, grade, decode, BUDGETS
from unseen import make, gold, independent
from installation import seal, restore, ident, unseal, source

MODEL = "043255bc5519ba456beb53e64d76dd66c468c6ad38390c297a1816eb5ca8dc0d"
STUDY = "1070bbba6aaa9b1abba3f116578ca2cc20f2f0395a8e1b4fbd8b9a9674a039d5"
ARMS = ("direct","round","learned","basis","plain","order","full","active","inverse","exhaustive")


def frozen():
    code = restore(MODEL)
    receipt = unseal("discovery.holo",STUDY)
    check = unseal("reader37.holo",MODEL)
    need(ident(receipt["event"])==check["trial"] and code==receipt["event"]["program"]
         and receipt["reader"]==MODEL, "training mismatch")
    need(source(*receipt["event"]["inputs"])==receipt["event"]["inputs"], "edited fitter")
    print("cold",decode(code),flush=True)
    return code


def trial(name,i,code):
    p = make(name,i)
    expected = set().union(*(gold(name,g,p.q) for g in p.offers))
    rows = {}
    for arm in ARMS:
        log = run(p,code,arm,log=True)
        events = log["events"]
        learned = {tag for t,tag,_,_ in events}
        need(learned<=expected and len(events)==len(learned), "bad exclusion")
        need(arm!="exhaustive" or learned==expected, "incomplete reference")
        need(sum(log["work"].values())==log["cost"], "unbalanced work")
        for j,row,answer in log["checked"]:
            need(independent(name,row)==answer, "bad certificate")
        bill = grade(p,log)
        if arm!="exhaustive":
            for budget,score in zip(BUDGETS,bill):
                if budget==BUDGETS[-1]:
                    continue
                short = run(p,code,arm,ceiling=budget)
                need(short["events"]==[e for e in events if e[0]<=budget],"budget peek")
            need(log["cost"]<=BUDGETS[-1],"over budget")
        rows[arm] = dict(grades=bill, spend=log["cost"], work=log["work"],
                         costed_checks=len(log["checked"]), changes=log["changes"],
                         moves=log["tried"], path=ident(log["path"]), trace=ident(log["checked"]),
                         final=p.bill(learned), rules=len(learned), events=events)
    return dict(index=i, arms=rows, ceiling=p.bill(expected), available=len(expected),
                offers=ident(p.offers), grades=ident([sorted(t) for t in p.truth]))


def summary(trials):
    total = {}
    for arm in ARMS:
        rows = [r["arms"][arm] for r in trials]
        delta = [sum(row["grades"])-sum(r["arms"]["direct"]["grades"])
                 for row,r in zip(rows,trials)]
        costs = Counter()
        for row in rows:
            costs.update(row["work"])
        total[arm] = dict(grades=list(map(sum,zip(*(t["grades"] for t in rows)))),
                          work=dict(costs), spend=sum(costs.values()),
                          checks=sum(t["costed_checks"] for t in rows),
                          changed=sum(bool(t["changes"]) for t in rows),
                          win=sum(x>0 for x in delta), tie=delta.count(0),
                          loss=sum(x<0 for x in delta), diff=sum(delta))
    return dict(arms=total, ceiling=sum(t["ceiling"] for t in trials))


def evaluate(code):
    result = {}
    for name in ("shift5","graph","clock"):
        ts = [trial(name,i,code) for i in range(32)]
        info = summary(ts)
        result[name] = dict(summary=info, panels=ts)
        print(name,"ceiling",info["ceiling"],flush=True)
        for arm,record in info["arms"].items():
            print(arm,*[record[k] for k in ("grades","spend","win","tie","loss","changed")],
                  flush=True)
    return result


if __name__=="__main__":
    need(argv[1:] in (["record"],["check"]), "record or check")
    data = evaluate(frozen())
    seal("transfer.holo",argv[1],dict(model=MODEL,results=data,
        sources=source("evaluate_ops.py","unseen.py")))
