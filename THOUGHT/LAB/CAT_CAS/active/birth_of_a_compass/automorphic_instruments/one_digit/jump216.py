"""One extra local proposal from the curvature of an exhausted path.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh jump216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from unittest.mock import patch

import numpy as np

from band216 import WIDTH, CEILING, SEALED, committed, finish, options, pins, require, routed
from choose188 import blind_map
from forecast202 import alarms
from window import grid
import anchor200
import forecast200 as base
import forecast206
import geometry200
import policy216
import queue216
import retry210
import search198
import select214
import shift212 as shift
import sparse214

SRC = ("jump216.py","JUMP216.md","geometry200.py","queue.json","policy.json",*queue216.SRC,*policy216.SRC)


def vertex(steps):
    u = [t["fit"]["wide"] for t in steps[-3:]]
    dx = [Q(w["r"])-Q(t["fit"]["global_r"]) for w,t in zip(u,steps[-3:],strict=True)]
    a,b,c = [Q(w["defect"]) for w in u]
    d = a-2*b+c
    if not (a>b>c and d>0 and all(x*dx[-1]>0 and abs(abs(x)-Q(1,100))<=Q(1,10**7) for x in dx)):
        return None
    step = (b-c)/d-Q(1,2)
    center = Q(u[-1]["r"])+step*dx[-1]
    if not (0<step<=8 and 8<=center<=CEILING):
        return None
    return dict(step=str(step),difference=str(d),center=float(center))


def exhausted(paths):
    ok = [j for j,path in enumerate(paths)
          if len(path)==9 and all(t["alarms"]==["edge"] for t in path)]
    for j in ok:
        require(all(a["fit"]["wide"]["r"]==b["fit"]["global_r"]
                    for a,b in zip(paths[j],paths[j][1:])),"Broken path")
    if not ok:
        return None
    return min(ok,key=lambda j:paths[j][-1]["fit"]["wide"]["defect"])


def trial(job):
    i,packet,paths = job
    j = exhausted(paths)
    proposal = vertex(paths[j]) if j is not None else None
    out = dict(packet=i,path=j,proposal=proposal,accepted=False,steps=[])
    if proposal is None:
        return out
    line = grid(WIDTH,8)[0]
    powers = np.exp(-line[:,None]*np.log(np.arange(1,513)))
    with routed(base,anchor200),base.band(),patch.object(search198,"locate",return_value=dict(global_r=proposal["center"])):
        v = anchor200.anchor(packet,powers,base.kernels(line))
    warning = alarms(v)
    if not 8<=v["fit"]["wide"]["r"]<=CEILING:
        warning.append("outside")
    step = dict(fit=v["fit"],ranks=v["ranks"],alarms=warning)
    out.update(steps=[step],accepted=not warning)
    return out


def generate(jobs,packets,table,args):
    attempts = blind_map(trial,jobs,args)
    with routed(retry210,forecast206,geometry200):
        extra = retry210.extend(packets,attempts,args)
        bills = [geometry200.bill({20},{"20":s["fit"]["wide"]},[],1) for a in attempts for s in a["steps"]]
        cost = geometry200.add(bills) if bills else None
    if extra:
        contour = sparse214.BoundedContour.build(1.50,1216)
        tasks = [(v["packet"],packets[v["packet"]],v["extension"]) for v in extra]
        with patch.object(shift,"ARMS",{"108":shift.ARMS["108"]}), \
                patch.multiple(shift.joint,LAST=shift.LAST,P=shift.P),patch.object(shift.design,"LAST",shift.LAST):
            forecasts = blind_map(lambda item:sparse214.predict(item,contour),tasks,args)
        for v,f in zip(extra,forecasts,strict=True):
            sel, = blind_map(select214.choose,[(v["packet"],f,v["wave"])],args)
            pol, = blind_map(policy216.forecast,[(f,sel,table)],args)
            v.update(sparse=f,selection=sel,policy=pol)
    return attempts,extra,cost


def run(args):
    committed(*SEALED)
    src = pins(*SRC)
    args.workers = 1
    def read(n):
        return queue216.load(n)
    queue = read("queue")
    packets = read("eleven")["packets"]
    logs = read("search")["logs"]
    edges = {t["packet"]:t for t in read("edges")["trace"]}
    trials = {t["packet"]:t["tries"] for t in queue["trials"]}
    jobs = []
    for i in queue["unresolved"]:
        edge = edges[i]
        paths = []
        if edge["start"] is not None:
            paths.append([logs[i][1]["tested"][edge["start"]],*edge["steps"]])
        paths.extend(t["steps"] for t in trials[i])
        jobs.append((i,packets[i],paths))
    attempts,extra,cost = generate(jobs,packets,read("policy")["table"],args)
    unresolved = [a["packet"] for a in attempts if not a["accepted"]]
    for a in attempts:
        print("One call",a["packet"],a["path"],a["proposal"],a["accepted"])
    require([a["packet"] for a in extra]==[a["packet"] for a in attempts if a["accepted"]],"Lost fit")
    finish("jump.json",src,args.write,trials=attempts,additions=extra,cost=cost,unresolved=unresolved,
           scope="One extra local fit per eligible rejected packet. Supplemental only.")


if __name__=="__main__":
    run(options(__doc__))
