"""Use only a decoded prior, a purchase pipe and the reader's observations to revise its schedule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
import json
import sys

from plans import (experiment,DURATIONS,GATES,START,LIMIT,OLD,SHORT,check,duration,digest,unpack)
from records import pack

PREVIOUS = [OLD,0,"policy"]
ONLINE = [OLD,0,"online"]
SENSOR = "policy"


def play_batch(spec,designs,n,collect):
    tx,rx = sys.stdout.buffer,sys.stdin.buffer
    rows = []
    tx.write(bytes([len(designs)]))
    tx.flush()
    if not designs:
        return rows
    for _ in range(n):
        session = experiment(*spec,designs,collect)
        acts = next(session)
        for j in range(LIMIT):
            tx.write(acts)
            tx.flush()
            reply = rx.read(len(designs))
            try:
                acts = session.send(reply)
            except StopIteration as finished:
                check(j==LIMIT-1,"Unfinished session")
                rows.append(finished.value)
        check(len(acts)==len(designs),"Partial session")
    return rows


def diagnose(rows):
    prior,online = [sum(r[j]["prefix"] for r in rows) for j in (0,1)]
    deficit = online-prior
    tests = [[i,0,SENSOR] for i in range(len(DURATIONS)) if i!=OLD and deficit>0]
    return dict(spent=START*len(rows),baseline=prior,online=online,deficit=deficit,tests=tests)


def learn(start,more):
    diagnosis = diagnose(start)
    trials = {OLD:[r[0] for r in start]}
    for j,(i,_,_) in enumerate(diagnosis["tests"]):
        trials[i] = [r[j] for r in more]
    scores = []
    for i,results in trials.items():
        check(len(results)==len(start),"Missing duration trial")
        scores.append([sum(r["hits"] for r in results),-duration(i),i])
    best,_,key = max(scores)
    risks = [sum(r["risks"][i] for r in trials[key]) for i in range(len(GATES))]
    gate = min(range(len(GATES)),key=risks.__getitem__)
    return dict(diagnosis=diagnosis,scores=scores,old_duration=START,new_duration=duration(key),
                gain=best-scores[0][0],risks=risks,prediction_gain=risks[0]-risks[gate],
                predicted_bits=len(start)*(LIMIT-duration(key)),proposal=[key,gate])


def validate(proposal,rows):
    key,gate = proposal
    diffs = [r[1]["hits"]-r[0]["hits"] for r in rows]
    return dict(proposal=proposal,validation=diffs,accepted=sum(diffs)>0,
                deployed=[key,gate if sum(diffs)>0 else 0])


def suite(proposal):
    d,g = proposal
    return dict(proposed=[d,g,SENSOR],duration=[d,0,SENSOR],trust=[OLD,g,SENSOR],
                parent=PREVIOUS,short=[SHORT,0,SENSOR],online=ONLINE,
                stay=[d,0,"stay"],fixed=[d,0,"fixed"],immediate=[d,g,"immediate"])


def develop(spec,n,v):
    initial = play_batch(spec,[PREVIOUS,ONLINE],n,True)
    more = play_batch(spec,diagnose(initial)["tests"],n,True)
    selection = learn(initial,more)
    key,gate = selection["proposal"]
    tests = play_batch(spec,[[key,0,SENSOR],[key,gate,SENSOR]],v,True)
    decision = validate([key,gate],tests)
    return dict(initial=initial,more=more,selection=selection,validation=tests,decision=decision)


if __name__=="__main__":
    operation,payload = sys.argv[1:]
    args = json.loads(payload)
    if operation=="learn":
        result = develop(*args)
    else:
        check(operation=="apply","Invalid command")
        spec,proposal,count = args
        plans = suite(proposal)
        rows = play_batch(spec,list(plans.values()),count,False)
        result = [dict(zip(plans,r,strict=True)) for r in rows]
    sys.stdout.buffer.write(pack(result))
