"""Continue the ranked trials on the abstained packet without reading any references.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh queue214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch
import numpy as np

from band214 import check,committed,finish,options,pins,require,routed,WIDTH,CEILING
from choose188 import blind_map
from forecast202 import alarms
import forecast200 as base
import forecast206
import anchor200
import retry210
import search198
from window import grid
import shift212 as shift
import sparse214
import select214

SRC = ("queue214.py","QUEUE214.md","search206.py","anchor200.py","forecast200.py","forecast202.py",
       "retry210.py","predict208.py","search.json","edges.json",*sparse214.SRC,*select214.SRC)


def order(log):
    selected = []
    for v,r in sorted(log["trials"]):
        if all(abs(r-t[1])>=.02 for t in selected):
            selected.append((v,r))
            if len(selected)==16:
                break
    require([x[1] for x in selected[:8]]==[t["global_r"] for t in log["candidates"]],"Rank drift")
    return selected


def follow(packet,logs):
    line = grid(WIDTH,8)[0]
    powers = np.exp(-line[:,None]*np.log(np.arange(1,513)))
    tried = []
    with routed(base,anchor200,retry210),base.band():
        sites = base.kernels(line)
        def attempt(r):
            with patch.object(search198,"locate",return_value=dict(global_r=r)):
                z = anchor200.anchor(packet,powers,sites)
            return dict(fit=z["fit"],ranks=z["ranks"],alarms=alarms(z))
        for j,start in ((1,8),(0,1)):
            log = logs[j]
            require(len(log["tested"])==start,"Previous trials")
            for rank,(loss,r) in enumerate(order(log)[start:],start+1):
                trial = attempt(r)
                extra = retry210.advance([trial],attempt)
                steps = [trial,*extra["steps"]]
                ok = not steps[-1]["alarms"] and 8<=steps[-1]["fit"]["wide"]["r"]<=CEILING
                tried.append(dict(sweep=j,rank=rank,loss=loss,steps=steps,accepted=ok))
                if ok:
                    return tried
    return tried


def run(args):
    committed("search","edges")
    src = pins(*SRC)
    i = 24
    require(check("edges.json")["remaining"]==[i],"Unexpected endpoint")
    packets = check("eleven.json")["packets"]
    logs = check("search.json")["logs"][i]
    args.workers = 1
    tries = blind_map(lambda _:follow(packets[i],logs),[None],args)[0]
    last = tries[-1]
    trace = [dict(packet=i,**last)]
    with routed(retry210,forecast206):
        extra = retry210.extend(packets,trace,args)
    added = None
    if extra:
        v, = extra
        contour = sparse214.BoundedContour.build(1.50,1216)
        with patch.object(shift,"ARMS",{"108":shift.ARMS["108"]}), \
                patch.multiple(shift.joint,LAST=shift.LAST,P=shift.P),patch.object(shift.design,"LAST",shift.LAST):
            point = blind_map(lambda job:sparse214.predict(job,contour),[(i,packets[i],v["extension"])],args)[0]
        selection = blind_map(select214.choose,[(i,point,v["wave"])],args)[0]
        added = dict(v,sparse=point,selection=selection)
    print("Additional trials",len(tries),"local fits",sum(len(v["steps"]) for v in tries),
          "last sweep",last["sweep"],"rank",last["rank"],"accepted",last["accepted"])
    finish("queue.json",src,args.write,packet=i,tries=tries,addition=added,
           scope="Supplemental forecast using the retained ranked trials. No credit on the registered test.")


if __name__=="__main__":
    run(options(__doc__))
