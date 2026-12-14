"""Commit exogenous prices and problem sequences with one response per purchased order.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how long a calibration takes to pay for itself and transfer that estimate to a different budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite horizon selection among measured learning procedures
"""
from hashlib import sha256
from random import Random
import json
import subprocess
import sys

import numpy as np

from lifetime import HERE,END,ident,check,digest,save,restore,decide,MODEL,KIND,BUDGET,TEST,estimate
from changing_sources import generate
from plans import compress

PRICE = "c58e52e1758f032078bd619387091e4867e65cc7db40c68221fb6a181c18df70"
FILES = ("market.py","parallel_orders.py","compare_orders.py","Payoff.lean")


def tasks(stage):
    check(stage in ("first","second"),"Wrong stage")
    items = [(stage,d,kind,240+i) for d in ("binary","graph")
             for kind,n in (("steady",8),("redraw",2)) for i in range(n)]
    Random(845329+(stage=="second")).shuffle(items)
    return items


def create(task):
    env = generate(*task)
    rng = Random(107272644+env["seed"])
    pools = env["pools"]
    s = rng.randrange(len(pools))
    labels,targets,rows = [],[],[]
    for _ in range(END):
        if task[2]=="redraw" or rng.randrange(env["delay"])==0:
            s = rng.randrange(len(pools))
        t = rng.choice(pools[s])
        labels.append(s)
        targets.append(t)
        rows.append(env["mapping"][t])
    env.update(state=labels,placements=targets,rows=rows,stamp=ident([env["bank"],pools,labels,targets]))
    return env


def run(spec,cases):
    worlds = [create(t) for t in cases]
    n = len(worlds)
    table = np.empty((END,n,10),dtype=np.uint8)
    ledger = sha256()
    args = json.dumps([n,*spec])
    reader = subprocess.Popen([sys.executable,"-B","-s",str(HERE/"parallel_orders.py"),args],
                              cwd=HERE,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    tx,rx = reader.stdin,reader.stdout
    try:
        for t,answers in enumerate(zip(*(z["rows"] for z in worlds),strict=True)):
            acts = rx.read(10*n)
            check(len(acts)==10*n and max(acts)<65,"Unexpected step")
            bits = bytes(z>>a&1 for i,z in enumerate(answers) for a in acts[10*i:10*i+10])
            tx.write(bits)
            tx.flush()
            ledger.update(acts+bits)
            vals = 2*np.frombuffer(acts,dtype=np.uint8)+np.frombuffer(bits,dtype=np.uint8)
            table[t] = vals.reshape(n,10)
            if (t+1)%32768==0:
                print(cases[0][0],t+1,flush=True)
        data = json.loads(rx.read())
    finally:
        tx.close()
        rx.close()
        status = reader.wait()
    check(status==0,"Reader failure")
    histories = []
    for i,env in enumerate(worlds):
        logs = [compress(row.tobytes()) for row in table[:,i].T]
        histories.append(dict(stamp=env["stamp"],price=env["cost"],logs=logs,
                              states=data["states"][i],end=data["end"][i]))
    return dict(pipe=ledger.hexdigest(),histories=histories)


def pins():
    return {name:digest((HERE/name).read_bytes()) for name in FILES}


def cold(stage,mode):
    from carry_revision import reopen
    recovered = reopen(MODEL)
    prices = restore("prices.holo",PRICE,KIND)
    check(estimate()==prices and prices["reader"]==recovered["spec"],"Changed price rule")
    selection = [decide(prices["rules"][0],h) for h in BUDGET]
    check(recovered["program"]==[1,8,0],"Unexpected parent")
    print("Recovered",stage,selection,recovered["program"],flush=True)
    jobs = tasks(stage)
    data = run(recovered["spec"],jobs)
    data.update(prices=PRICE,model=MODEL,source=pins(),stage=stage,
                choice=selection,inherited=recovered,jobs=[list(x) for x in jobs])
    save(stage+".holo",mode,data,TEST)


if __name__=="__main__":
    cold(*sys.argv[1:])
