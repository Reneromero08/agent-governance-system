"""Expose an anonymous intervention interface. Keep the arithmetic reader separate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh learn246.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover influential assumptions from anonymous intervention results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import Counter
import json
import subprocess
import sys

from bound235 import load,pins
from fit244 import FIRST,wave
from inspect240 import columns
from peel227 import HERE,need,encoded,save,mode,digest
from screen241 import rows
from train245 import (FILE as OLD, SOURCES as BASE, READER as ARITHMETIC,
                      public, lesson_rows, conflicts, shuffle, oracle)

FILE = "learned246.json"
BLIND = "blind246.py"
SRC = ("PLAN246.md",BLIND,"learn246.py",OLD,*BASE)


def lessons():
    gas = rows("mixed")
    _,sha = wave(FIRST)
    seed,tape = lesson_rows(public(columns(gas,(7,),False)))
    prior = load(OLD)
    need(len(gas)==2*FIRST and sha==prior["wave"] and digest(encoded(seed))==prior["seed"]
         and tape==prior["report_tape"],"Different training rows")
    return seed,conflicts(),sha,tape


def answers(seed,edges):
    # For grading and routing only. Precompute each physically different
    # result once. A student is charged only for answers actually requested.
    table = []
    for row in seed:
        outcomes = []
        for s in range(1<<len(row[4:])):
            v = row[:4]+tuple(0 if s>>j&1 else a for j,a in enumerate(row[4:]))
            outcomes.append(oracle(v,edges))
        table.append(outcomes)
    return table


def panels(table):
    order = shuffle(range(len(table)),"246/ordering")
    return dict(full=order,
                silent=[i for i in order if table[i][0] and
                        all(table[i][0]==table[i][s] for s in (1,2,4))],
                binary=[i for i in order if all(table[i][s] for s in (0,1,2,4))])


def projected(mask,positions):
    # Positions in the front panel are unrelated to the order of effects.
    return sum(1<<i for i,k in enumerate(positions) if k>=0 and mask>>k&1)


def interact(script,request,reply):
    with subprocess.Popen([sys.executable,"-I","-B","-S",str(HERE/script)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as worker:
        print(json.dumps(request),file=worker.stdin,flush=True)
        final = None
        for line in worker.stdout:
            msg = json.loads(line)
            if isinstance(msg,dict) and "ask" not in msg:
                final = msg
                break
            print(json.dumps(reply(msg)),file=worker.stdin,flush=True)
        worker.stdin.close()
        need(worker.wait()==0 and final is not None,"Reader failed")
    return final


def session(size,order,table):
    # Additional positions are read-only replicas. Even the original
    # columns are never visible to the intervention reader.
    layout = shuffle(range(size),"246/sockets")
    positions = [layout.index(k) for k in (4,5,6)]
    request = [size,[not table[i][0] for i in order]]
    trace = []
    def teacher(msg):
        i,s = msg
        need(type(i)==type(s)==int and 0<=i<len(order) and 0<s<1<<size,"Request")
        y = not table[order[i]][projected(s,positions)]
        trace.append([i,s,int(y)])
        return y
    result = interact(BLIND,request,teacher)
    need(result["trace"]==trace,"Query accounting")
    certificate = sum(len(a)+len(b)-int(0 in a or 0 in b) for a,b in result["frontier"])
    return dict(layout=layout,baseline=request[1],request=digest(encoded(request)),
                questions=len(trace),presses=sum(s.bit_count() for _,s,_ in trace),
                certificate=certificate,**result)


def transfer(seed,edges,discovery):
    # Only discovered addresses are forwarded, even on failure. Study 245
    # receives no correction from the actual list of effective positions.
    layout = discovery["layout"]
    task_order = shuffle(edges,"246/outputs")
    encode = lambda v:[v[i] for i in layout]
    decode = lambda v:[v[layout.index(k)] for k in range(len(layout))]
    packet = dict(seed=[[encode(x),oracle(x,task_order)] for x in seed],
                  tasks=len(edges),knobs=discovery["actions"])
    calls = 0
    allowed = {tuple(x[:4]) for x in seed}
    def respond(msg):
        nonlocal calls
        vals = decode(msg["ask"])
        need(tuple(vals[:4]) in allowed,"Report channel proposed for arithmetic adjustment")
        calls += 1
        return oracle(vals,task_order)
    model = interact(ARITHMETIC,packet,respond)["result"]
    need(model["queries"]==calls,"Arithmetic accounting")
    for name in ("passive","active"):
        f = model[name]
        f["outputs"] = [f["outputs"][task_order.index(e)] for e in edges]
        f["atoms"] = [decode(a) for a in f["atoms"]]
    return model


def train():
    seed,edges,sha,tape = lessons()
    table = answers(seed,edges)
    groups = panels(table)
    sessions = {}
    for k,indices in groups.items():
        for n in (7,14):
            d = session(n,indices,table)
            sessions[k+str(n)] = d
            print(k,n,len(indices),d["actions"],d["questions"],"certificate",d["certificate"],
                  "presses",d["presses"],"witnesses",d["witnesses"],flush=True)
    m = transfer(seed,edges,sessions["full7"])
    print("Arithmetic stage",m["queries"],m["active"]["atoms"],flush=True)
    return dict(inputs=pins(*SRC),seed=digest(encoded(seed)),wave=sha,tape=tape,
                cases=groups,answers=digest(encoded(table)),sessions=sessions,
                arithmetic=m,edges=edges)


if __name__=="__main__":
    write = mode()
    save(FILE,encoded(train()),write)
