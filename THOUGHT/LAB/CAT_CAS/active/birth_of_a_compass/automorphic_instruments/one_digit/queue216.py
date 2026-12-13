"""Apply the fixed continuation to every remaining abstention using only retained candidates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh queue216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch
import json

from band216 import CEILING, HERE, committed, finish, options, pins, path, routed, require
from choose188 import blind_map
import forecast206
import queue214
import retry210
import select214
import shift212 as shift
import sparse214

SRC = ("queue216.py","forecast212.py","forecast206.py","retry210.py","selection.json",*queue214.SRC)


def load(name):
    return json.loads((HERE/path(name+".json")).read_bytes())


def run(args):
    committed("edges","search")
    src = pins(*SRC)
    packets = load("eleven")["packets"]
    logs = load("search")["logs"]
    remaining = load("edges")["remaining"]
    require(remaining==[i for i,x in enumerate(load("selection")["rows"]) if x is None],"Lost abstention")
    args.workers = 1
    jobs = [(packets[i],logs[i]) for i in remaining]
    with routed(queue214,retry210,forecast206):
        histories = blind_map(lambda item:queue214.follow(*item),jobs,args)
        trials = [dict(packet=i,tries=t) for i,t in zip(remaining,histories,strict=True)]
        chosen = [dict(packet=i,**t[-1]) for i,t in zip(remaining,histories,strict=True) if t and t[-1]["accepted"]]
        for x in trials:
            verify(x,logs[x["packet"]])
        additions = retry210.extend(packets,chosen,args)
    if additions:
        contour = sparse214.BoundedContour.build(1.50,1216)
        tasks = [(v["packet"],packets[v["packet"]],v["extension"]) for v in additions]
        with patch.object(shift,"ARMS",{"108":shift.ARMS["108"]}), \
                patch.multiple(shift.joint,LAST=shift.LAST,P=shift.P),patch.object(shift.design,"LAST",shift.LAST):
            forecasts = blind_map(lambda item:sparse214.predict(item,contour),tasks,args)
        choices = blind_map(select214.choose,[(v["packet"],f,v["wave"]) for v,f in
                                             zip(additions,forecasts,strict=True)],args)
        for v,f,c in zip(additions,forecasts,choices,strict=True):
            v.update(sparse=f,selection=c)
    accepted = [a["packet"] for a in additions]
    require(accepted==[t["packet"] for t in chosen],"Recovery missing")
    unresolved = [i for i in remaining if i not in accepted]
    print("Continue",remaining,"accepted",accepted,"unresolved",unresolved,flush=True)
    for x in trials:
        print(x["packet"],[(t["sweep"],t["rank"],len(t["steps"])) for t in x["tries"]])
    finish("queue.json",src,args.write,trials=trials,additions=additions,unresolved=unresolved,
           scope="Primary method includes the frozen queue. Keep the pre-queue panel for comparison.")


def verify(row,logs):
    require([len(v["tested"]) for v in logs]==[1,8],"Ineligible search")
    order = [(j,k,loss,r) for j,start in ((1,8),(0,1))
             for k,(loss,r) in enumerate(queue214.order(logs[j])[start:],start+1)]
    t = row["tries"]
    require(len(t)<=len(order) and not any(v["accepted"] for v in t[:-1]),"Incorrect stop")
    require(len(t)==len(order) or (t and t[-1]["accepted"]),"Premature stop")
    for v,(j,k,loss,r) in zip(t,order):
        steps = v["steps"]
        require((v["sweep"],v["rank"],v["loss"])==(j,k,loss) and 1<=len(steps)<=9,"Queue drift")
        for a in steps[:-1]:
            require(a["alarms"]==["edge"],"Invalid edge")
        for a in steps:
            require(a["fit"]["global_r"]==r,"Changed candidate")
            r = a["fit"]["wide"]["r"]
        require(v["accepted"]==(not steps[-1]["alarms"] and 8<=r<=CEILING),"Eligibility")


def merge(queue,sparse,choices):
    sparse,choices = list(sparse),list(choices)
    for v in queue["additions"]:
        i = v["packet"]
        require(sparse[i]["abstained"] and choices[i] is None,"Overwrite")
        sparse[i],choices[i] = v["sparse"],v["selection"]
    require(queue["unresolved"]==[i for i,s in enumerate(sparse) if s["abstained"]],"Lost missing packet")
    return sparse,choices


if __name__=="__main__":
    run(options(__doc__))
