"""Teach a conservative compatibility question on earlier measurements only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh train245.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize shared measurements to schedule a zero-error rank code
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from array import array
from hashlib import sha256
from itertools import combinations
from random import Random
import json
import subprocess
import sys

from bound235 import pins,load
from fit244 import P, CUT, FIRST, FIT, SRC, clashes, labels, LINKS, wave
from forecast241 import C,T,H,Y,E
from inspect240 import columns
from peel227 import HERE,need,digest,encoded,mode,save
from screen241 import rows

FILE = "trained245.json"
READER = "reader245.py"
SOURCES = ("PLAN245.md","train245.py",READER,"fit244.py",FIT,*SRC)
BUDGET = (C*H,T*Y,T*E)


def public(data):
    centers = []
    for lo,hi in data[2]:
        need(hi-lo==2*H,"A clipped report requires a different instrument")
        centers.append(lo+H)
    return centers


def features(x,t):
    return tuple(sorted(C*x[i] for i in t))+BUDGET


def lesson_rows(x):
    # A fixed density-biased sample and a uniform control. No labels used.
    tape = array("q",x)
    raw = digest(tape)
    order = sorted(range(len(x)),key=tape.__getitem__)
    try:
        tape[:] = array("q",(tape[i] for i in order))
        need(digest(tape)!=raw,"Tape not used")
        stream = range(len(x))
        windows = [tuple(range(i,i+4)) for i in range(len(x)-3)]
        rng = Random(245)
        for _ in range(128):
            i,j = sorted(rng.sample(range(len(x)-1),2))
            if i+1<j:
                windows.append((i,i+1,j,j+1))
            windows.append(tuple(sorted(rng.sample(stream,4))))
        seed = list(dict.fromkeys(features(tape,t) for t in windows))
    finally:
        original = array("q",tape)
        for i,j in enumerate(order):
            tape[j] = original[i]
        need(digest(tape)==raw,"Tape not restored")
    return seed,raw


def conflicts():
    # Which anonymous rank words require a comparison? Take the old
    # equality rule as given. Hide the identity of every task from the worker.
    return sorted({(P.index(a),P.index(b)) for (a,b),_,_ in clashes(LINKS,labels())})


def oracle(channels,edges):
    # Propagate each row through x, then y, then pilot uncertainty.
    # Keep each hidden packet free to take any value in the resulting box.
    ranges = []
    for x in channels[:4]:
        lo = hi = x
        for d in channels[4:]:
            need(d>=0,"Invalid uncertainty")
            lo,hi = lo-d,hi+d
        ranges.append((lo,hi))
    possible = []
    for w in P:
        packet = [None]*len(w)
        for i,j in enumerate(w):
            packet[j] = ranges[i]
        possible.append(packet)
    out = 0
    for k,(i,j) in enumerate(edges):
        if all(max(a,c)<=min(b,d) for (a,b),(c,d) in zip(possible[i],possible[j])):
            out |= 1<<k
    return out


def shuffle(seq,salt):
    return sorted(seq,key=lambda a:sha256((salt+repr(a)).encode("ascii")).digest())


def isolated(seed,edges,salt="Study245"):
    layout = shuffle(range(7),salt+"/channel")
    tasks = shuffle(edges,salt+"/task")
    pack = lambda v:[v[i] for i in layout]
    def decode(vector):
        return [vector[layout.index(i)] for i in range(len(layout))]
    packet = dict(seed=[[pack(x),oracle(x,tasks)] for x in seed],tasks=len(tasks),
                  knobs=[j for j,i in enumerate(layout) if i>=4])
    allowed = {tuple(x[:4]) for x in seed}
    count = 0
    with subprocess.Popen([sys.executable,"-I","-B","-S",str(HERE/READER)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as worker:
        print(json.dumps(packet),file=worker.stdin,flush=True)
        for line in worker.stdout:
            m = json.loads(line)
            if "result" in m:
                break
            q = decode(m["ask"])
            need(tuple(q[:4]) in allowed,"Unauthorized context")
            count += 1
            print(oracle(q,tasks),file=worker.stdin,flush=True)
        worker.stdin.close()
        need(worker.wait()==0 and "result" in m,"Reader failed")
    result = m["result"]
    need(result["queries"]==count,"Query accounting")
    for key in ("passive","active"):
        model = result[key]
        model["atoms"] = [decode(f) for f in model["atoms"]]
        model["outputs"] = [model["outputs"][tasks.index(e)] for e in edges]
    return dict(layout=layout,task_order=digest(encoded(tasks)),request=digest(encoded(packet)),
                **result)


def train():
    gas = rows("mixed")
    need(len(gas)==CUT,"No later rows in training")
    _,sha = wave(FIRST)
    need(sha==load(FIT)["wave"],"Prefix changed")
    x = public(columns(gas,(7,),False))
    seed,tape = lesson_rows(x)
    tasks = conflicts()
    fit = isolated(seed,tasks)
    print("Training contexts",len(seed),"tasks",len(tasks),"queries",fit["queries"],
          "contradictions",fit["varying"],"passive probe errors",fit["passive_probe_errors"])
    for name in ("passive","active"):
        print(name,fit[name]["atoms"],fit[name]["rules"],flush=True)
    return dict(inputs=pins(*SOURCES),train_rows=len(gas),wave=sha,report_tape=tape,
                seed=digest(encoded(seed)),edges=tasks,fit=fit)


if __name__=="__main__":
    write = mode()
    save(FILE,encoded(train()),write)
