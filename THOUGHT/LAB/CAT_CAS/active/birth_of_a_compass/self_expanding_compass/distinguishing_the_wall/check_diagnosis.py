"""Construct anonymous rational harmonic channels and independently verify every decision, counterexample and minimal bill.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose where a decision was lost and replay two computational controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear observation models and sensitivity checks on pinned computational examples
"""
from collections import Counter
from copy import deepcopy
from fractions import Fraction as Q
from itertools import combinations
from random import Random
import sys

from decision_span import diagnose
from archive import HERE,check,digest,save

KIND = "compass.decision_witness.v1"


def harmonic(m,t,sign):
    # cos(phi)+i sin(phi)=(t+i)^2/(1+t^2). Clear a known,
    # positive common denominator within each pair of readings.
    a,b = t*t-1,sign*2*t
    x,y = 1,0
    row = [(t*t+1)**m]
    for j in range(1,m+1):
        x,y = a*x-b*y,b*x+a*y
        factor = (t*t+1)**(m-j)
        row.extend((x*factor,y*factor))
    return row


def combine(a,b,n=1):
    return [x+n*y for x,y in zip(a,b,strict=True)]


def mix(rows,rng):
    new = [r[:] for r in rows]
    for _ in range(2*len(new) if len(new)>1 else 0):
        i,j = rng.sample(range(len(new)),2)
        new[i] = combine(new[i],new[j],rng.choice([-1,1]))
    rng.shuffle(new)
    return new


def cases():
    rng = Random(869902)
    jobs = []
    for m in range(1,5):
        d = 2*m+1
        for rep in range(4):
            # Rows of an invertible integer change of coordinates.
            basis = mix([[int(i==j) for j in range(d)] for i in range(d)],rng)
            def transform(a):
                return [sum(x*y for x,y in zip(a,col,strict=True)) for col in zip(*basis,strict=True)]
            target = basis[2]
            angles = rng.sample(range(2,11),m)
            pairs = [(transform(harmonic(m,t,1)),transform(harmonic(m,t,-1))) for t in angles]
            both = [u for pair in pairs for u in pair]
            even = [combine(a,b) for a,b in pairs]
            # All summaries are functions of the raw record. Recombine
            # existing measurements freely, never mix the future probes.
            for name,memory,raw,sensors,expected,cost in (
                    ("resolved",both,both,[],"ready",0),
                    ("forgotten",even,both,[],"recover",0),
                    ("one_missing",both[:-1],both[:-1],both,"measure",1),
                    ("directions",even,even,both,"measure",m),
                    ("even_only",even,even,even,"inaccessible",0)):
                offers = list(sensors)
                rng.shuffle(offers)
                obs = [mix(memory,rng),mix(raw,rng),offers,target]
                jobs.append((name,m,rep,obs,expected,cost))
    rng.shuffle(jobs)
    return jobs


def value(a,b):
    return sum(Q(x)*Q(y) for x,y in zip(a,b,strict=True))


def confirm(certificate,rows,target):
    if "decoder" in certificate:
        w = certificate["decoder"]
        check(len(w)==len(rows) and all(value(w,col)==x for col,x in
              zip(zip(*rows,strict=True),target,strict=True)),"Invalid reconstruction")
        return True
    v = certificate["direction"]
    check(all(value(row,v)==0 for row in rows) and value(target,v)==1,"Invalid opposite pair")
    return False


def verify(obs,r):
    memory,raw,offers,target = obs
    here = confirm(r["memory"],memory,target)
    kept = confirm(r["raw"],raw,target)
    reachable = confirm(r["complete"],raw+offers,target)
    decision = "ready" if here else "recover" if kept else "measure" if reachable else "inaccessible"
    check(decision==r["decision"] and (not here or kept) and (not kept or reachable),
          "Contradictory access verdict")
    selected = r["purchases"]
    if decision!="measure":
        check(not selected and not r["failed"],"Unnecessary purchase")
        return
    check(selected and selected==sorted(set(selected)) and max(selected)<len(offers) and
          min(selected)>=0,"Bad sensor index")
    check(confirm(r["after"],raw+[offers[j] for j in selected],target),"Failed repair")
    cheaper = {c for k in range(1,len(selected)) for c in combinations(range(len(offers)),k)}
    for c,cert in r["failed"]:
        check(not confirm(cert,raw+[offers[j] for j in c],target),"Cheaper repair")
        cheaper.discard(tuple(c))
    check(not cheaper,"Missing lower-cost witnesses")


def run(mode):
    outcomes = []
    rejected = 0
    for name,m,rep,obs,expected,cost in cases():
        result = diagnose(*obs)
        verify(obs,result)
        check(result["decision"]==expected and len(result["purchases"])==cost,
              "Failed physical case "+str((name,m,rep)))
        changed = deepcopy(result)
        field = changed["memory"]
        if "direction" in field:
            field["direction"] = ["0"]*len(obs[-1])
        else:
            field["decoder"] = ["0"]*len(obs[0])
        try:
            verify(obs,changed)
        except ValueError:
            rejected += 1
        else:
            raise ValueError("Accepted false report")
        outcomes.append(dict(family=name,degree=m,presentation=rep,observation=obs,report=result))
    summary = dict(labels=dict(Counter(r["report"]["decision"] for r in outcomes)),
                   trials=len(outcomes),negative=rejected,
                   cost=sum(len(r["report"]["purchases"]) for r in outcomes),
                   excluded=sum(len(r["report"]["failed"]) for r in outcomes))
    print(summary)
    files = ("METHOD.md","decision_span.py","check_diagnosis.py","archive.py")
    data = dict(summary=summary,cases=outcomes,source={f:digest((HERE/f).read_bytes()) for f in files})
    save("decisions.holo",mode,data,KIND)


if __name__=="__main__":
    run(*sys.argv[1:])
