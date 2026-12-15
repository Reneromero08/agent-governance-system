"""Choose a transfer schedule for speed and another for the smallest live bank.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: select across two transfer schedules, three clause layouts and two exact message widths
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/transfer_search.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
import resource
from time import perf_counter_ns as now

import cavity_search as panel
import transfer_leaf as leaf
from transfer_build import METHODS,properties,require,read,digest,HERE,z

SEED=0x7aef0010
TRAIN=((29,171,11,15,4),(112,457,27,32,4),(241,1051,16,16,6),(480,2027,20,24,4))
HELD=((37,182,8,12,4),(152,742,16,16,6),(281,1257,21,25,4),
      (410,1987,16,20,6),(520,3119,16,16,6),(600,4096,32,37,4))
KEYS=(leaf.R2,leaf.OFFSET,*METHODS)


def choose(rows):
    scores=panel.stats(rows)
    fastest=lambda k:scores[k]["checked"]["median"]
    smallest=min(properties(k)["size"] for k in METHODS)
    return dict(speed=max(METHODS,key=fastest),
                compact=max((k for k in METHODS if properties(k)["size"]==smallest),key=fastest))


def selected():
    doc=read("transfer_search")
    require(doc["selected"]==choose(doc["training"]) and doc["summary"]==panel.stats(doc["held"]),"Selection")
    for name in ("transfer_search","check_transfer_steps"):
        for k,v in read(name)["sources"].items():
            z.build.pin(HERE/k,v)
    return doc["selected"]


def frontier(rows):
    scores=panel.stats(rows)
    def pair(k):
        return properties(k)["size"],scores[k]["checked"]["median"]
    points={k:pair(k) for k in METHODS}
    return [k for k,(x,y) in points.items() if not any(
            u<=x and v>=y and (u,v)!=(x,y) for u,v in points.values())]


def run():
    start=now()
    engines,build={},{}
    with ExitStack() as stack:
        for key in KEYS:
            mark=now()
            engines[key]=leaf.Leaf(stack,key)
            build[key]=dict(**engines[key].info,ns=now()-mark)
        training=panel.panel(TRAIN,SEED,engines,4)
        picked=choose(training)
        held=panel.panel(HELD,SEED+51,engines,6)
    files=("transfer_search.py","check_transfer_steps.json","cavity_search.py","transfer_leaf.py","transfer_build.py")
    return dict(training=training,training_summary=panel.stats(training),selected=picked,held=held,
                summary=panel.stats(held),frontier=frontier(held),build=build,
                parameters={k:properties(k) for k in METHODS},
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={k:digest((HERE/k).read_bytes()) for k in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
