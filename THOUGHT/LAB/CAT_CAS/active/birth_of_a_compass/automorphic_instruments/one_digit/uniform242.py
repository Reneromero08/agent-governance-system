"""Uniform arrival orders on the original 76 levels, with paired readers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh uniform242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the cost of island recovery without selecting a winning start
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter
from random import Random
from statistics import mean,median

from arrival242 import fixed
from bound235 import load,pins
from compass_reliable import run_live
from partial242 import Archive
from peel227 import encoded,mode,need,save
from trace_order242 import Grade,pack,unpack,seal

PLAN = "f3b50b4160201df274c33f8e449240de798632804cd33b17b48c98d828bbf424"


def run(write):
    need(pins("UNIFORM_PLAN242.md")["UNIFORM_PLAN242.md"]==PLAN,"Random plan")
    rng = Random(242)
    logs = []
    with Archive() as a:
        for j in range(10000):
            order = rng.sample(list(range(a.n)),a.n)
            for name,closest in (("original",False),("closest",True)):
                log = run_live(a.n,a.read,fixed(order),closest)
                need([i for i,_,_ in log]==order,"Wrong shuffle")
                logs.append((name,[j],[],pack(log)))
    snapshot = seal(logs)
    print("Sealed random orders",snapshot,flush=True)
    judge = Grade()
    old = load("stream242.json")["cases"]
    floor = load("gap242.json")["bounds"]["final"]["lower_bound"]
    data = {"original":[],"closest":[]}
    for key,(j,),_,record in logs:
        c = judge.cost(list(unpack(record)))
        if key=="original" and j<76:
            need(old[f"shuffle{j:02d}"]["total"]==c,"Changed historical shuffle")
        need(c>=floor and j==len(data[key]),"Unexpected cost or order")
        data[key].append(c)
    result = {}
    for name,v in data.items():
        summary = dict(trials=len(v),minimum=min(v),maximum=max(v),median=median(v),
                       mean=mean(v),hits=v.count(floor))
        print(name,summary,flush=True)
        result[name] = dict(summary,histogram=dict(Counter(v)),costs=bytes(v).hex())
    diff = Counter(b-a for a,b in zip(*data.values(),strict=True))
    need(snapshot==seal(logs),"Shuffle transcript changed")
    src = pins("UNIFORM_PLAN242.md","uniform242.py","trace_order242.py",
               "arrival242.py","compass_reliable.py","sample242.json","offset242.json",
               "stream242.py","partial242.py","compass_lazy.py","stream242.json",
               "mera242.json","gap242.json")
    save("uniform242.json",encoded(dict(inputs=src,panels=result,seal=snapshot,
                                       prefixes=a.n*len(logs),paired_difference=dict(diff))),write)


if __name__=="__main__":
    run(mode())
