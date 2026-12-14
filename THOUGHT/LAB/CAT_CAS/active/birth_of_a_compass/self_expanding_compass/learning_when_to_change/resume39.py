"""Run the chosen routines live after restarting with one carried bit or a reset.

FRAME: calibration
CONSTRUCTION INPUTS: frozen controller and halfway active method only
VERIFICATION INPUTS: sealed uninterrupted decisions, paired reset, competing single trigger
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from itertools import islice
from random import Random
import sys
from operator39 import require, solve, port
from sessions39 import session, reference, FAMILIES
from grade39 import SETS, cold, MODEL, move
from reader39 import load, seal, sources, ident

STREAMS = "4bc65745b3f4e1be4485416ca8d5d90d921bbbcf691275e911f2d77d9cc07510"


def serve(jobs,code,rule,plan,state):
    trace = []
    for i,(row,q,seed) in enumerate(jobs):
        x,op = port(row,q,seed)
        ans,bill,_,_,_,_,site = solve(code,rule,state,x,op)
        last = i+1==len(jobs)
        nxt = state if last else move(plan,state,site)
        price = sum(bill)+int(not last)+int(nxt!=state)
        trace.append([state,ans,price,site,nxt])
        require(ans==reference(row,q) and op.calls==bill[2],"live answer")
        state = nxt
    return sum(t[2] for t in trace),state,ident(trace)


def diagnostics(records,length):
    # Secondary paired contrast with the simple crossing trigger,
    # on the same streams and with the same stratification as the primary.
    def paired(rs):
        return round(1e6*(1-sum(x["learned"] for x in rs)/sum(x["cross"] for x in rs)))
    groups = [[r["prefixes"][str(length)] for r in records if r["name"]==k] for k in FAMILIES]
    rng = Random(3930999)
    gains = sorted(paired([rng.choice(g) for g in groups for _ in g]) for _ in range(2000))
    return dict(gain=paired(sum(groups,[])),ci=[gains[50],gains[1949]])


def resume(mode,recovered):
    (_,code),(rule,_,plan),_ = recovered
    packet = load("sessions39.holo",STREAMS)
    require(packet["reader"]==MODEL and packet["inputs"]==sources("grade39.py"),"sessions")
    results = {}
    for key,(base,count,length,lo,hi) in SETS.items():
        records = packet["results"][key]["records"]
        outcomes = []
        require(len(records)==count*len(FAMILIES),"samples")
        for r in records:
            cp = r["checkpoint"]
            name,seed = r["name"],r["seed"]
            batch = list(islice(session(name,seed,length,lo,hi),length//2,None))
            spend,end,trace = serve(batch,code,rule,plan,cp["state"])
            reset,_,_ = serve(batch,code,rule,plan,plan[0])
            require((spend+cp["prefix"],end,trace)==(cp["total"],cp["end"],cp["trace"]),
                    "restarted trace")
            outcomes.append([name,seed,spend,reset])
        report = dict(carry=sum(x[2] for x in outcomes), reset=sum(x[3] for x in outcomes),
                wins=sum(x[2]<x[3] for x in outcomes), losses=sum(x[2]>x[3] for x in outcomes),
                cross_ppm=diagnostics(records,length))
        print(key,report,flush=True)
        results[key] = dict(summary=report,events=outcomes)
    return seal("resume39.holo",mode,dict(reader=MODEL,streams=STREAMS,
                    results=results,inputs=sources("resume39.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    resume(sys.argv[1],cold())
