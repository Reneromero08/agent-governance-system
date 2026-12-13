"""Replay the unadjusted probe menus on a nonzero origin after observing the downstream cancellation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
import json

from probe_memory import MOVES,TREES,ROOT,cli,digest,load,save
from price_oracle import Meter,boolean,check
from realize_probe import deploy

OLD = "3aa691396478ed8f5042218a4bdd22d97d5c1fb217b4228ae0f51c60494aecce"
PIN = "30f6db7be4161bb1f79f700295e86bdee0eaf70137c7ccad1fa242c3d9b1f97e"


def exercise(write,scored):
    old = (ROOT.parent/"learning_when_to_stop"/"first.holo").read_bytes()
    raw = (ROOT/"scores.json").read_bytes()
    check(digest(old)==OLD and digest(raw)==scored,"Evidence changed")
    earlier = json.loads(old)["geometry"]["coordinates"]["data"]["blocks"]
    offers = load("choices.holo",MOVES,PIN)
    plans = load("probes.holo",TREES,offers["probes"])
    observations = []
    for source,block,offer,row in zip(earlier,plans["blocks"],offers["offers"],
                                      json.loads(raw)["results"],strict=True):
        r = block["rank"]
        origin = 5+(3<<r)
        check(row["physical"]["chosen"][0]==origin,"Expected cancellation")
        meter = Meter(source["tree"])
        nodes = block["graphs"]["active"]["nodes"]
        log = []
        i = 0
        while "request" in nodes[i]:
            node = nodes[i]
            f = boolean(r,node["request"])
            # The acquisition occurs before any frame adjustment.
            q = dict(offer,tasks=[["probe",hex(f)]])
            test = deploy(meter,q,{origin:[None]},scored)
            observed = test["paid"]
            check(observed==meter.price(node["request"])[origin],"Wrong raw observation")
            index,rem = divmod(observed-meter.reference,4)
            check(not rem,"Incompatible price")
            i = dict(node["children"])[index]
            check(origin in nodes[i]["live"],"Lost origin")
            log.append(dict(price=observed,branch=i,served=test["served"],receipts=test["receipts"]))
        check(nodes[i]["live"]==meter.class_for[origin],"Unresolved class")
        observations.append(dict(rank=r,origin=origin,live=nodes[i]["live"],probes=log))
        print("Unadjusted",r,origin,nodes[i]["live"],[x["price"] for x in log],flush=True)
    save("origin.json",dict(scored=scored,observations=observations),write)


if __name__=="__main__":
    exercise(*cli(1))
