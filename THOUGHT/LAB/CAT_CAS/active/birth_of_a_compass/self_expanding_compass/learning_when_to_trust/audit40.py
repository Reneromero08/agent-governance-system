"""Replay from the saved state in an independent process with no rival fees.

FRAME: calibration
CONSTRUCTION INPUTS: frozen instruction, active method and base-three state at halfway
VERIFICATION INPUTS: scalar prediction for every state, withheld traces and rank checks
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from collections import Counter
import sys
from trust40 import (compile_rule, forecast, decide, update, vote, play, require, solve, port)
from grade40 import (MODEL, ORDERS, switched, reference, load, cold, seal, sources, ident)

SWITCH = "07fadf39bdeae090699f31f20ccef3790cab516dd3ab388339085692888967cd"


def exhaustive(policy,table):
    counts = Counter()
    d = 0
    while 3**d<len(table):
        d += 1
    require(3**d==len(table),"trit length")
    for s,v in enumerate(table):
        seq = [(s//3**i)%3-1 for i in range(d)]
        z = forecast(policy[2],seq)
        require(decide(z,policy[1])==v and table[-1-s]==-v,"scalar mismatch")
        counts[str(v)] += 1
        for x in (-1,0,1):
            shifted = [x]+seq[:-1]
            idx = sum((j+1)*3**i for i,j in enumerate(shifted))
            require((3*s+x+1)%len(table)==idx,"shift error")
    return dict(states=len(table),counts=dict(counts),transitions=3*len(table),trace=ident(table))


def live(jobs,code,rule,policy,table,arm,state):
    trace = []
    for i,(row,q,seed) in enumerate(jobs):
        x,op = port(row,q,seed)
        ans,bill,_,_,_,_,site = solve(code,rule,arm,x,op)
        if i+1<len(jobs):
            state,nxt,signal,target = update(table,policy,state,arm,site)
        else:
            nxt,signal,target = arm,0,0
        trace.append([arm,sum(bill),site,state,signal,target,nxt])
        require(reference(row,q)==ans and op.calls==bill[2],"independent verification")
        arm = nxt
    return trace


def cost(trace):
    return sum(r[1]+int(r[0]!=r[-1]) for r in trace)+len(trace)-1


def check(mode,data):
    (_,code),(rule,_,_),policy,_linear,_peer = data
    table = compile_rule(policy)
    exhaustive_result = exhaustive(policy,table)
    results = {}
    receipt = load("switch40.holo",SWITCH)
    require(receipt["reader"]==MODEL and receipt["inputs"]==sources("grade40.py"),"switch")
    for key in ("primary","large"):
        carried = reset = identical = count = 0
        for r in receipt[key]["records"]:
            jobs,_ = switched(r["seed"],ORDERS[r["order"]],key=="large")
            h = len(jobs)//2
            state = len(table)//2
            trace = live(jobs,code,rule,policy,table,17,state)
            require(ident(trace)==r["actions"] and cost(trace)==r["cost"]["learned"],"live")
            # There is no data for unchosen arms in this book, even for the old jobs.
            hidden = [(None,None,{a:b},{a:s}) for a,b,s,*_ in trace]
            require(play(hidden,policy,table,True)[2]==trace,"requires counterfactual")
            cp = r["checkpoint"]
            tail = live(jobs[h:],code,rule,policy,table,cp["action"],cp["state"])
            require(ident(tail)==cp["end"] and tail==trace[h:],"saved trace")
            # The decision entering the second half was already paid.
            boundary = 1+int(trace[h-1][0]!=cp["action"])
            require(cost(tail)+boundary==cp["suffix"],"saved cost")
            start_over = live(jobs[h:],code,rule,policy,table,17,state)
            carried += cost(tail)
            reset += cost(start_over)
            identical += int(tail==start_over)
            count += len(jobs)
        results[key] = dict(jobs=count,restarts=len(receipt[key]["records"]),carry=carried,
                            reset=reset,identical=identical)
    print("live checks",exhaustive_result,results,flush=True)
    return seal("audit40.holo",mode,dict(reader=MODEL,stream=SWITCH,live=results,
                exhaustive=exhaustive_result,inputs=sources("audit40.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    check(sys.argv[1],cold())
